import random
import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from path_config import BASE_PATH
sys.path.append(BASE_PATH)
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import optimizer
from torch.utils.data import DataLoader, Dataset, IterableDataset
import torch.multiprocessing as mp
import time
import json
from tqdm import tqdm
from transformers.models.llama.modeling_llama import LlamaForCausalLM
import argparse
from instruction_prepare_data import get_examples
from model.modeling import get_model, save_adapter, load_adapter
from instruction_dataloader import get_dataset
import logging
import wandb
from util.utils import setup, count_parameters, get_wsd_scheduler, training_step
from util.utils import add_resume_args, check_resume_args, save_resume_checkpoint, load_resume_checkpoint, remove_resume_checkpoint

# 配置日志，同时输出到屏幕和文件
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler('log.txt', mode='w'),
        logging.StreamHandler()
    ]
)
torch.manual_seed(12345)
np.random.seed(12345)
random.seed(12345)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work_dir', type=str, default='compressLLM_test', required=False, help='Directory including the configuration file, for saving model')
    parser.add_argument('--port', type=str, default='14527', required=False, help='port for ddp training')
    add_resume_args(parser)
    return parser.parse_args()



# Training process
def train(rank, args, world_size):

    if rank==0:
        wandb.init(project="local-experiment", entity="1762204162-", mode="disabled")


    with open(args.work_dir+"/config.json") as f:
        config=json.load(f)

    setup(rank, world_size, args.port)
    torch.cuda.set_device(rank)
    training_config = config["sft_training_config"]
    task_config = config['sft_task_config']
    config["data_config"]["model_id"] = training_config["model_id"]

    train_examples, eval_examples = get_examples(**config["data_config"])

    ###############################预先在准备数据时打乱了#########################################
    # random.seed(rank)
    # random.shuffle(train_examples)
    ############################################################################################
    # cal the total step
    training_steps = len(train_examples)//training_config["total_batch_size"]

    # Optional step budget for the pilot. get_wsd_scheduler is warmup(300) + ConstantLR --
    # there is no decay phase despite the name -- so truncating here is schedule-neutral:
    # a max_train_steps run is exactly the first N steps of the full run.
    max_train_steps = training_config.get("max_train_steps")
    if max_train_steps and max_train_steps < training_steps:
        training_steps = max_train_steps
        if rank == 0:
            logging.info(f"[INFO] max_train_steps={max_train_steps}: truncating to "
                         f"{training_steps*training_config['total_batch_size']} examples")

    # drop last examples
    train_examples = train_examples[:training_steps*training_config["total_batch_size"]]
    if rank==0:
        logging.info(f"[INFO] total_examples:{len(train_examples)} | training_steps:{training_steps}")
        
    # assigning data to each GPU individually
    example_num_per_gpu = len(train_examples) // training_config["device_count"]
    start_index = rank * example_num_per_gpu
    end_index = start_index + example_num_per_gpu
    train_examples = train_examples[start_index:end_index]

    logging.info(f"[INFO] rank{rank} training examples[{start_index}:{end_index}] | example_nums:{len(train_examples)} | training_steps:{training_steps}")

    # Instantiate the model and move it to the corresponding GPU
    model = get_model(training_config["model_id"], task_config, rank)
    model = load_adapter(model, save_path_and_name=args.work_dir+'/output/adapter.pt', log=False)

    # check non-frozen parameters
    if rank == 0:
        count_parameters(model, config)

    # Instantiate  optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config["learning_rate"], betas=(0.9, 0.95), weight_decay=0.1)
    scheduler = get_wsd_scheduler(optimizer, training_steps)

    accumulation_steps = training_config["gradient_accumulation_steps"]
    checkpoint_step = training_config.get("checkpoint_step", 500)
    # optimizer steps at which to keep a *named* adapter copy, so a mid-training
    # checkpoint can be evaluated without disturbing the final one (plan-v2 T1)
    extra_checkpoint_steps = set(training_config.get("extra_checkpoint_steps", []))
    step_num = 0
    info_list = []
    if args.resume:
        # overrides the pretrain adapter loaded above with the SFT progress
        step_num, info_list = load_resume_checkpoint(args.work_dir, model, optimizer, scheduler,
                                                     training_config, task_config, world_size, training_steps)
        train_examples = train_examples[step_num * training_config['batch_size_per_device']:]

    ddp_model = DDP(model, device_ids=[rank] ,find_unused_parameters=True)

    # Instantiate the data loader
    dataset = get_dataset(task_config["task_type"], train_examples, training_config['batch_size_per_device'],
                          add_query_ids=task_config.get("encoder_query", False),
                          multi_query_max=task_config.get("multi_query_max", 0), tokenizer=model.tokenizer)

    loader = DataLoader(dataset, batch_size=None)

    optimizer.zero_grad()
    ddp_model.train()

    # keep run_time cumulative across resumes
    start_time = time.time() - (info_list[-1]["run_time(hours)"] * 3600 if info_list else 0)
                    
    for epoch in range(1):

        def save():
            if rank!=0:
                return
            with open(os.path.join(args.work_dir,"output/instruction_info.json"),'w') as f:
                json.dump(info_list,f,indent=4)

            with open(os.path.join(args.work_dir,"output/config.json"),'w') as f:
                json.dump(config,f,indent=4)
                
            save_adapter(ddp_model.module,save_path_and_name=os.path.join(args.work_dir,"output/instruction_adapter.pt"))

        if rank == 0:
            progress_bar = tqdm(total=training_steps*accumulation_steps, initial=step_num)

        for inputs in loader:
            step_num += 1
            if step_num % accumulation_steps == 0:
                loss = training_step(ddp_model,inputs,rank,accumulation_steps)
            else:
                with ddp_model.no_sync():
                    loss = training_step(ddp_model,inputs,rank,accumulation_steps)

            info_list.append({
                "run_time(hours)":(time.time()- start_time)/3600,
                "total_steps":training_steps,
                "steps":step_num/accumulation_steps, 
                "training_loss":loss, 
                "learning_rate":optimizer.param_groups[0]['lr']})
            
            if rank==0:
                wandb.log({
                    "run_time(hours)":(time.time()- start_time)/3600,
                    "total_steps":training_steps,
                    "steps":step_num/accumulation_steps, 
                    "training_loss":loss, 
                    "learning_rate":optimizer.param_groups[0]['lr']})

            if step_num % accumulation_steps == 0:
                
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), training_config["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step_num % (training_config["log_step"]*accumulation_steps) == 0:
                if rank == 0:
                    logging.info(info_list[-1])
    
            if step_num % (training_config["save_step"]*accumulation_steps) == 0:
                save()
            if rank == 0 and step_num % accumulation_steps == 0:
                opt_step = step_num // accumulation_steps
                if opt_step in extra_checkpoint_steps:
                    name = os.path.join(args.work_dir, f"output/instruction_adapter_step{opt_step}.pt")
                    save_adapter(ddp_model.module, save_path_and_name=name)
                    logging.info(f"[INFO] extra checkpoint at optimizer step {opt_step} -> {name}")
            if rank == 0 and step_num % (checkpoint_step*accumulation_steps) == 0:
                save_resume_checkpoint(args.work_dir, ddp_model.module, optimizer, scheduler, step_num, info_list,
                                       training_config, task_config, world_size, training_steps)
            if rank == 0:
                progress_bar.update(1)
        if rank == 0:
            progress_bar.close()
        save()
        if rank == 0:
            remove_resume_checkpoint(args.work_dir)



# Launch multi-process training
if __name__ == "__main__":
    args = parse_args()
    check_resume_args(args)
    world_size = torch.cuda.device_count()
    # world_size = 4
    mp.spawn(train,
             args=(args,world_size),
             nprocs=world_size,
             join=True)

"""
CUDA_VISIBLE_DEVICES=0,1,2,3 python ./instruction_trainer.py --work_dir '../experiment/debug/quick' --port 12314
"""




