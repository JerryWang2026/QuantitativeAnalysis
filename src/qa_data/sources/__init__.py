from __future__ import annotations

from qa_data.sources.base import ADJUST_CHOICES, DAILY_COLUMNS, DataSource

SOURCES = ("akshare", "tushare")


def get_source(name: str = "akshare", **kwargs) -> DataSource:
    if name == "akshare":
        from qa_data.sources.akshare_source import AkShareSource

        return AkShareSource(**kwargs)
    if name == "tushare":
        from qa_data.sources.tushare_source import TushareSource

        return TushareSource(**kwargs)
    raise ValueError(f"Unknown source {name!r}; choose from {SOURCES}")


__all__ = ["ADJUST_CHOICES", "DAILY_COLUMNS", "DataSource", "SOURCES", "get_source"]
