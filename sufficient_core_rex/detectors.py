from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from .core.types import DetectionRecord, MutantBatch
from .mutants import MutantCache


def _as_rbox(values: Sequence[float]) -> tuple[float, float, float, float, float]:
    if len(values) != 5:
        raise ValueError(f"Expected 5 rbox values, got {len(values)}")
    return tuple(float(value) for value in values)  # type: ignore[return-value]


def parse_detection_records(raw_detections: Iterable[object]) -> list[DetectionRecord]:
    results: list[DetectionRecord] = []
    for item in raw_detections:
        if isinstance(item, DetectionRecord):
            results.append(item)
            continue
        if isinstance(item, dict):
            results.append(
                DetectionRecord(
                    class_id=int(item["class_id"]),
                    rbox=_as_rbox(item["rbox"]),
                    conf=float(item["conf"]),
                )
            )
            continue
        if isinstance(item, (tuple, list)) and len(item) == 3:
            class_id, rbox, conf = item
            results.append(
                DetectionRecord(
                    class_id=int(class_id),
                    rbox=_as_rbox(rbox),
                    conf=float(conf),
                )
            )
            continue
        raise TypeError(f"Unsupported detection record: {item!r}")
    return results


class CallableDetectorRunner:
    """Detector runner backed by a user-provided batch callable."""

    def __init__(self, detector_fn: Callable[[object], Sequence[Sequence[object]]]) -> None:
        self._detector_fn = detector_fn

    def run_batch(self, mutant_batch: MutantBatch) -> dict[str, list[DetectionRecord]]:
        if not mutant_batch.records:
            return {}
        raw_batch = self._detector_fn(mutant_batch.tensor_batch)
        if len(raw_batch) != len(mutant_batch.records):
            raise ValueError("Detector output count does not match mutant batch size.")
        return {
            record.mutant_id: parse_detection_records(raw_detections)
            for record, raw_detections in zip(mutant_batch.records, raw_batch)
        }


class CachedDetectorRunner:
    """Memoize detector outputs by mutant_id."""

    def __init__(self, base_runner: CallableDetectorRunner, cache: MutantCache | None = None) -> None:
        self.base_runner = base_runner
        self.cache = cache or MutantCache()

    def run_batch(self, mutant_batch: MutantBatch) -> dict[str, list[DetectionRecord]]:
        pending_records = [record for record in mutant_batch.records if not self.cache.has(record.mutant_id)]
        result: dict[str, list[DetectionRecord]] = {}
        if pending_records:
            record_index = {record.mutant_id: idx for idx, record in enumerate(mutant_batch.records)}
            pending_tensors = mutant_batch.tensor_batch[[record_index[record.mutant_id] for record in pending_records]]
            pending_batch = MutantBatch(tensor_batch=pending_tensors, records=pending_records)
            fresh = self.base_runner.run_batch(pending_batch)
            for mutant_id, detections in fresh.items():
                self.cache.set(mutant_id, detections)
        for record in mutant_batch.records:
            result[record.mutant_id] = list(self.cache.get(record.mutant_id) or [])
        return result
