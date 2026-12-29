"""Writes producer output into a corpus file of a bounded size."""
import hashlib
import os
import random
import time


class CorpusWriter:
    """Deduplicates records, optionally shuffles them locally and writes up to a byte budget.

    The file gets its final name only when complete. A failed download is retried from the
    start of the stream; records written before the failure are recognised and skipped.
    """

    def __init__(self, path, byte_budget, shuffle_buffer=0, attempts=4, retry_delay=15.0):
        self._path = path
        self._budget = byte_budget
        self._buffer_size = shuffle_buffer
        self._attempts = attempts
        self._retry_delay = retry_delay

    def write(self, producer):
        seen, written, count = set(), 0, 0
        partial = self._path.with_name(self._path.name + '.tmp')
        with partial.open('w', encoding='utf-8', newline='\n') as output:
            for attempt in range(1, self._attempts + 1):
                try:
                    for record in self._shuffled(self._unique(producer.records(), seen)):
                        line = record + '\n'
                        output.write(line)
                        written += len(line.encode('utf-8'))
                        count += 1
                        if written >= self._budget:
                            break
                    break
                except (ConnectionError, TimeoutError, OSError) as error:
                    if attempt == self._attempts:
                        raise
                    print(f'[data] {self._path.name}: {error}; retry {attempt}', flush=True)
                    time.sleep(self._retry_delay * attempt)
        if count == 0:
            partial.unlink()
            raise RuntimeError(f'{self._path.name}: no records passed the filters; check the dataset schema')
        os.replace(partial, self._path)
        print(f'[data] {self._path.name}: {count} records, {written / 1e6:.0f} of {self._budget / 1e6:.0f} MB',
              flush=True)

    @staticmethod
    def _unique(records, seen):
        for record in records:
            digest = hashlib.blake2b(record.encode('utf-8'), digest_size=8).digest()
            if digest not in seen:
                seen.add(digest)
                yield record

    def _shuffled(self, records):
        """Reservoir style shuffle: breaks up the source ordering of small dialogue datasets."""
        if self._buffer_size <= 0:
            yield from records
            return
        rng = random.Random(0)
        buffer = []
        for record in records:
            if len(buffer) < self._buffer_size:
                buffer.append(record)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = record
        rng.shuffle(buffer)
        yield from buffer
