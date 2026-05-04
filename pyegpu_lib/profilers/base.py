from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set


@dataclass(frozen=True)
class ProfilerInfo:
    name: str
    description: str
    manual_mode_safe: bool = True


class ProfilerOutputKind(str, Enum):
    STREAM_EVENTS = "stream_events"
    END_OF_RUN_MAP = "end_of_run_map"


class Profiler(ABC):
    info: ProfilerInfo

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose

    @property
    def name(self) -> str:
        return self.info.name

    @abstractmethod
    def emit_bpf_sections(self, kernels: List[str]) -> str:
        raise NotImplementedError

    @abstractmethod
    def parse_server_log(
        self,
        log_text: str,
        kernel_names: Optional[Sequence[str]] = None,
    ) -> Dict:
        raise NotImplementedError

    def sampling_scope(self) -> str:
        return "single"

    def suppresses_profiler_names(self) -> Set[str]:
        return set()

    def output_kind(self) -> ProfilerOutputKind:
        return ProfilerOutputKind.END_OF_RUN_MAP

    def event_tag(self) -> Optional[str]:
        return None

    def allow_verbose_map_dump(self) -> bool:
        return False

    def format_verbose_output(self, parsed_result: Dict) -> List[str]:
        del parsed_result
        return []
