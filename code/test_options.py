"""No-model regression checks for configuration and dispatch."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from options import normalized_config,validate_options,modern_runtime,MODELS


class OptionTests(unittest.TestCase):
    def config(self,**kw):
        c=json.loads((Path(__file__).parent/'config.example.json').read_text());c.update(zero_temporal_bias=False,self_attention_context='self_reference' if kw.get('backend')=='cogvideox_2b' else 'legacy_reference');c.update(kw)
        return normalized_config(c)

    def test_all_backends_and_masks(self):
        for backend in MODELS:
            for mask in ('attention','sam2','grounded_sam2','hybrid','file'):
                c=self.config(backend=backend,model_id=MODELS[backend][0],
                    frames=9 if backend=='cogvideox_2b' else 4,mask_backend=mask,
                    mask_dir='/tmp/masks',mask_boxes=[[0,0,20,20]],mask_prompt='flowers')
                validate_options(c)
                self.assertEqual(modern_runtime(c),backend!='sd14' or mask!='attention')

    def test_self_context_default_and_validation(self):
        self.assertEqual(normalized_config({})['self_attention_context'],'self_reference_previous')
        self.assertTrue(modern_runtime(self.config(self_attention_context='self')))
        for mode in ('reference', 'self_unknown', ['self']):
            with self.assertRaises(ValueError):validate_options(self.config(self_attention_context=mode))
        with self.assertRaises(ValueError):validate_options(self.config(runtime='legacy',self_attention_context='self'))

    def test_invalid_combinations(self):
        variants=[dict(backend='cogvideox_2b',frames=4),dict(mask_backend='sam2',mask_boxes=[],mask_points=[]),
            dict(mask_backend='hybrid',mask_hybrid_source='file',mask_dir=''),
            dict(mask_backend='file',mask_dir=''),dict(runtime='legacy',backend='sd21'),
            dict(inversion_method='direct',inversion_relaxation=.5),dict(attention_storage='unknown'),
            dict(attention_heads=-1),dict(attention_heads=1.5),dict(attention_max_queries=0),
            dict(attention_storage='stream',stream_cache_ram_gib=-1),
            dict(attention_storage='disk',backend='cogvideox_2b',frames=9,attention_max_queries=0)]
        for kw in variants:
            with self.subTest(kw=kw),self.assertRaises(ValueError):validate_options(self.config(**kw))

    def test_legacy_direct_dispatch(self):
        import launch
        c=self.config(inversion_method='direct',inversion_iterations=5)
        with patch('run.main') as execute:
            launch.main(c)
            sent=execute.call_args.args[0]
            self.assertEqual(sent['inversion_iterations'],1)
            self.assertEqual(sent['inversion_method'],'fixed_point')

    def test_stream_is_independent_of_model_and_solver(self):
        for backend in MODELS:
            for method in ('direct','fixed_point'):
                c=self.config(backend=backend,model_id=MODELS[backend][0],attention_storage='stream',
                    attention_heads=0,attention_max_queries=0,
                    frames=9 if backend=='cogvideox_2b' else 4,inversion_method=method)
                validate_options(c)
                self.assertTrue(modern_runtime(c))
        self.assertEqual(normalized_config(dict(backend='sd21',attention_storage='stream'))['attention_heads'],0)

    def test_guidance_of_exactly_one_is_allowed_but_below_one_is_not(self):
        validate_options(normalized_config(self.config(guidance=1.)))   # no classifier-free guidance: identical to the source path
        with self.assertRaises(ValueError):validate_options(normalized_config(self.config(guidance=.5)))

    def test_transformer_dtype_option_is_cogvideox_only_and_validated(self):
        self.assertEqual(normalized_config(self.config())['transformer_dtype'],'float16')
        validate_options(normalized_config(self.config(backend='cogvideox_2b',frames=9,transformer_dtype='float32',self_attention_context='self_reference')))
        with self.assertRaises(ValueError):validate_options(normalized_config(self.config(transformer_dtype='float32')))   # image backends
        with self.assertRaises(ValueError):validate_options(normalized_config(self.config(transformer_dtype='bfloat16')))

    def test_source_trajectory_option_is_validated(self):
        c=normalized_config(self.config(attention_storage='stream'));self.assertEqual(c['source_trajectory'],'replay')
        validate_options(normalized_config(self.config(attention_storage='stream',source_trajectory='inversion')))
        validate_options(normalized_config(self.config(attention_storage='stream',source_trajectory='anchor')))
        with self.assertRaises(ValueError):validate_options(normalized_config(self.config(attention_storage='stream',source_trajectory='teacher')))
        with self.assertRaises(ValueError):validate_options(normalized_config(self.config(attention_storage='disk',source_trajectory='inversion')))

    def test_empty_source_prompt_needs_an_explicit_opt_in(self):
        with self.assertRaises(ValueError):validate_options(normalized_config(self.config(source_prompt='')))
        validate_options(normalized_config(self.config(source_prompt='',allow_empty_source_prompt=True)))
        with self.assertRaises(ValueError):validate_options(normalized_config(self.config(target_prompt='',allow_empty_source_prompt=True)))


if __name__=='__main__':unittest.main()
