# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import random
import unittest

from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _ragged_all_to_all_layout,
)


class TestRaggedAllToAllLayout(unittest.TestCase):
    def test_sender_offsets_match_receiver_layout(self):
        # A non-identity participant order: layouts are indexed by position.
        participants = (2, 0, 3, 1, 5, 4)
        rng = random.Random(0)
        pair_numel = {
            (source, destination): rng.choice((0, 1, 900, 1024, 5000))
            for source, destination in itertools.product(participants, repeat=2)
        }
        pair_numel = {pair: numel for pair, numel in pair_numel.items() if numel}
        layouts = {
            participant: _ragged_all_to_all_layout(
                pair_numel, participants, participant, 1024, 128
            )
            for participant in participants
        }
        position = {participant: index for index, participant in enumerate(participants)}
        for source, destination in itertools.product(participants, repeat=2):
            send_layout, send_starts, _ = layouts[source]
            recv_layout, _, recv_starts = layouts[destination]
            s, d = position[source], position[destination]
            rows = -(-pair_numel.get((source, destination), 0) // 1024) * 8
            self.assertEqual(send_layout.send_sizes[d], rows)
            self.assertEqual(recv_layout.recv_sizes[s], rows)
            # Where the sender writes in the receiver's output is where the
            # receiver unpacks that source's segment.
            self.assertEqual(send_layout.output_offsets[d] * 128, recv_starts[s])
            self.assertEqual(send_layout.input_offsets[d] * 128, send_starts[d])
        for layout, _, _ in layouts.values():
            self.assertGreaterEqual(layout.input_rows, sum(layout.send_sizes))
            self.assertGreaterEqual(layout.output_rows, sum(layout.recv_sizes))
        self.assertEqual(len({layout.input_rows for layout, _, _ in layouts.values()}), 1)


if __name__ == "__main__":
    unittest.main()
