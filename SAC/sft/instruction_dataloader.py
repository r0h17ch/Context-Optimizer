from torch.utils.data import DataLoader, Dataset, IterableDataset
import torch


def derive_query_ids(example):
    """The question prefix of `lm_targets`, i.e. exactly the `question_ids` built in
    instruction_prepare_data.get_ids: "\\n### Question:\\n" + question + "\\n### Answer:\\n".

    For train examples `lm_targets` is question_ids + answer_ids and
    `instruction_target` is ([-100] * len(question_ids) + answer_ids)[1:], so the number
    of -100 entries is len(question_ids) - 1 and the prefix length is that count + 1.
    For eval examples `lm_targets` is already the question alone.

    Deriving it here keeps the 1.9 GB tokenised cache valid -- rebuilding it to add one
    field would cost ~30 min of tokenisation for information already present.
    """
    target = example.get("instruction_target")
    if target is None:
        return example["lm_targets"]
    n_query = int((target == -100).sum()) + 1
    return example["lm_targets"][:n_query]


class MultiQuery:
    """Multi-question encoder queries (question-batched compression training). Each training query becomes
    "\n### Question:\n" + q_1 + "\n" + ... + "\n" + q_n + "\n### Answer:\n" with the TARGET question at a random
    position among n ~ U{1..max_n} questions; the other questions come from examples sharing the same context when
    available, otherwise from random examples. Exactly the template `longdoc_eval.qbtok` uses at test time."""
    def __init__(self, examples, max_n, tokenizer_ids, seed=1234):
        import random, hashlib
        self.max_n, self.rng = max_n, random.Random(seed)
        self.pre, self.suf, self.nl = tokenizer_ids
        self.bare, by_ctx, self.ctx = [], {}, []
        for i, ex in enumerate(examples):
            q = derive_query_ids(ex).tolist()
            assert q[:len(self.pre)] == self.pre and q[-len(self.suf):] == self.suf, "query template mismatch"
            self.bare.append(q[len(self.pre):-len(self.suf)])
            h = hashlib.md5(ex["input_ids"].numpy().tobytes()).hexdigest()
            by_ctx.setdefault(h, []).append(i); self.ctx.append(h)
        self.by_ctx = by_ctx
        multi = sum(len(v) > 1 for v in by_ctx.values())
        print(f"[multi_query] {len(examples)} examples, {len(by_ctx)} contexts ({multi} with >1 question), max_n={max_n}")

    def __call__(self, i):
        n = self.rng.randint(1, self.max_n)
        same = [j for j in self.by_ctx[self.ctx[i]] if j != i]; self.rng.shuffle(same)
        others = same[:n - 1]
        while len(others) < n - 1:
            j = self.rng.randrange(len(self.bare))
            if j != i and j not in others: others.append(j)
        qs = [self.bare[j] for j in others]; qs.insert(self.rng.randint(0, len(qs)), self.bare[i])
        out = list(self.pre)
        for k, q in enumerate(qs): out += (self.nl if k else []) + q
        return torch.LongTensor(out + self.suf)


class CompressDataset(IterableDataset):
    def __init__(self, examples, batch_size, add_query_ids=False, multi_query=None):
        super(CompressDataset).__init__()
        self.examples = examples
        self.batch_size = batch_size
        self.add_query_ids = add_query_ids
        self.multi_query = multi_query

    def __iter__(self):
        keys = list(self.examples[0].keys())
        if self.add_query_ids:
            keys.append("query_ids")
        batch = {key: [] for key in keys}
        count = 0  # 初始化计数器

        for ex_i, example in enumerate(self.examples):
            for key, value in example.items():
                batch[key].append(value)
            if self.add_query_ids:
                batch["query_ids"].append(self.multi_query(ex_i) if self.multi_query else derive_query_ids(example))

            count += 1  # 更新计数器

            # 当计数器达到 batch_size 时 yield 批次
            if count == self.batch_size:
                # yield {key: torch.stack(value) for key, value in batch.items()}
                # only for batch_size == 1
                assert self.batch_size==1
                yield {key: torch.stack(value) if value[0] is not None else None for key, value in batch.items()}
                batch = {key: [] for key in batch}  # 重置批次
                count = 0  # 重置计数器


def get_dataset(task_type, examples, batch_size, add_query_ids=False, multi_query_max=0, tokenizer=None):
    if task_type == "Compress":
        mq = None
        if add_query_ids and multi_query_max > 1:
            ids = lambda t: tokenizer(t, add_special_tokens=False)["input_ids"]
            mq = MultiQuery(examples, multi_query_max, (ids("\n### Question:\n"), ids("\n### Answer:\n"), ids("\n")))
        return CompressDataset(examples, batch_size, add_query_ids=add_query_ids, multi_query=mq)

    raise Exception("Don't exist [{task_type}] task.")
