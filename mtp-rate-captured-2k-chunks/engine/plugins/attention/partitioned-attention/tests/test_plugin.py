from crit_plugins.testing import PluginTestCase

USE = {"kv_cache": "attention-state"}


class PartitionedAttentionTests(PluginTestCase):
    def test_it_has_the_attention_interface(self):
        self.assertImplements(self.assemble(USE))

    def test_it_takes_the_output_gate_only_where_its_kernels_fuse_it(self):
        # attention:fused: sigmoid_mul on decode rows and rounds through crit's kernels on CUDA, unless fusion is off;
        # a call fuses() refuses raises before it reads anything
        attention = self.assemble(USE)["attention"]
        cuda = attention.device_form.kernels is not None and self.device() == "cuda"
        self.assertEqual(attention.fuses("sigmoid_mul", False), cuda)
        self.assertFalse(attention.fuses("sigmoid_mul", True))
        self.assertFalse(attention.fuses("gated_add", False))
        self.assertFalse(self.assemble(USE, options={"fusion": "off"})["attention"].fuses("sigmoid_mul", False))
        if not cuda:
            with self.assertRaisesRegex(ValueError, "takes no fused sigmoid_mul"):
                attention.forward(0, None, None, None, epilogue=("sigmoid_mul", None))

    def test_merged_partials_equal_attention_over_the_whole_sequence(self):
        for world in (1, 2, 3, 5):
            self.assertMatchesReference(USE, {"world": world}, atol=1e-12, rtol=1e-10)
