"""Keep UCM's PD cache ownership and Prompt writeback rules."""

import logging
from contextvars import ContextVar
from functools import wraps

logger = logging.getLogger(__name__)
_stored_insert = ContextVar("ucm_pd_stored_insert", default=None)


def _insert_stored(cache, params, anchor):
    token = _stored_insert.set((cache, anchor))
    try:
        return cache.insert(params)
    finally:
        _stored_insert.reset(token)
