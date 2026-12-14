"""Cache the author's exact stop predicate on append-only greedy trajectories."""

from eval.utils import KeyWordsCriteria as OriginalKeyWordsCriteria


class CachedKeyWordsCriteria(OriginalKeyWordsCriteria):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._seen = None
        self._processed = 0

    def __call__(self, input_ids, scores, **kwargs):
        rows = input_ids[:, self.prompt_length :].tolist()
        length = len(rows[0])
        if self._seen is None or len(self._seen) != len(rows) or length < self._processed:
            self._seen = [False] * len(rows)
            self._processed = 0
        for index, ids in enumerate(rows):
            if self._seen[index]:
                continue
            for j in range(self._processed + 1, length + 1):
                for stop_ids, stop_sequence in zip(self.stop_id_sequences, self.stop_sequences):
                    text = self.tokenizer.decode(ids[max(j - len(stop_ids) - 3, 0) : j])
                    if text.endswith(stop_sequence):
                        self._seen[index] = True
                        break
                if self._seen[index]:
                    break
        self._processed = length
        return all(self._seen)
