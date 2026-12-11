"""Shared excursion policy for runtime capture and training revalidation."""
from dataclasses import dataclass, field

SUSTAINED_EXCURSION_LIMIT_FRAMES = 5
SPECTRUM_ENDPOINT_TOLERANCE_NS = 45_000_000


@dataclass
class ExcursionState:
    consecutive: int = 0
    peak_consecutive: int = 0
    spike_frames: int = 0
    stamps_ns: list = field(default_factory=list)

    def add_stamp(self, stamp_ns: int) -> None:
        self.stamps_ns.append(stamp_ns)
        if len(self.stamps_ns) > 8:
            self.stamps_ns.pop(0)


def update_excursion(state: ExcursionState, exceeded: bool) -> bool:
    """Advance a trusted, source-ordered force frame; return sustained failure."""
    if exceeded:
        state.consecutive += 1
        state.spike_frames += 1
        state.peak_consecutive = max(state.peak_consecutive, state.consecutive)
    else:
        state.consecutive = 0
    return state.consecutive >= SUSTAINED_EXCURSION_LIMIT_FRAMES


def excluded_spectrum_window(stamp_ns: int) -> tuple[int, int]:
    return (stamp_ns - SPECTRUM_ENDPOINT_TOLERANCE_NS,
            stamp_ns + SPECTRUM_ENDPOINT_TOLERANCE_NS)


def spectrum_affected_by_excursion(spectrum_stamp_ns: int, force_stamps_ns) -> bool:
    """A spectrum aligned to an excursion endpoint is never a negative label."""
    return any(abs(spectrum_stamp_ns - stamp) <= SPECTRUM_ENDPOINT_TOLERANCE_NS
               for stamp in force_stamps_ns)
