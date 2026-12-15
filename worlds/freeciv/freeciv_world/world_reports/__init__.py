"""Text world reports from CivRealm game state recordings."""

from .config import ReportConfig
from .txt_report import generate_txt_report

__all__ = ['ReportConfig', 'generate_txt_report']
