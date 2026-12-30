"""Align the final DSA Indexer payload with native PD destinations."""

from functools import wraps


def apply():
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.common.conn import CommonKVSender

    original = CommonKVSender._prepare_send_indices
    if getattr(original, "_ucm_dsa_delta", False):
        return

    @wraps(original)
    def prepare_send_indices(self, kv_indices, state_indices=None):
        result = original(self, kv_indices, state_indices)
        indices, index_slice, last, skip = result
        if skip or not last or not state_indices:
            return result

        mgr = self.kv_mgr
        types = mgr.kv_args.state_types
        if StateType.DSA not in types:
            return result

        # All real peers share one final state list. Legacy receivers still
        # advertise full Indexer rows even when KV has a prefix hit.
        i = types.index(StateType.DSA)
        src = state_indices[i]
        peers = mgr.transfer_infos.get(self.bootstrap_room, {})
        sizes = {
            len(peer.dst_state_indices[i]) if i < len(peer.dst_state_indices) else None
            for peer in list(peers.values())
            if not peer.is_dummy
        }
        if not sizes or sizes == {len(src)}:
            return result
        # num_kv_indices covers the whole suffix, before chunking and CP slicing.
        if sizes != {self.num_kv_indices} or self.num_kv_indices > len(src):
            mgr.conclude_failure(
                bootstrap_room=self.bootstrap_room,
                failure_reason="Incompatible DSA Indexer destination page counts",
            )
            return indices, index_slice, last, True
        state_indices[i] = src[len(src) - self.num_kv_indices :]
        return result

    prepare_send_indices._ucm_dsa_delta = True
    CommonKVSender._prepare_send_indices = prepare_send_indices
