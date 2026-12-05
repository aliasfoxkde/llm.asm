#!/usr/bin/env python3
"""Tests per-variant type counts and decoder coverage reconciliation."""
from __future__ import annotations
import unittest
from audit_inkling_quant_coverage import audit,FORMATS
class CoverageAuditTests(unittest.TestCase):
 def test_both_artifacts_have_704_records_and_all_15_types(self):
  result=audit();self.assertEqual(result['formats_with_decoder_or_reader_code'],15)
  self.assertEqual([a['tensor_count'] for a in result['artifacts']],[704,704])
  self.assertEqual([len(a['types']) for a in result['artifacts']],[15,15])
 def test_per_variant_count_difference_is_preserved(self):
  a,b=audit()['artifacts'];ca={x['type_id']:x['inventory_tensors'] for x in a['types']};cb={x['type_id']:x['inventory_tensors'] for x in b['types']}
  self.assertEqual((ca[23],cb[23]),(10,37));self.assertEqual(next(x for x in a['types'] if x['type_id']==23)['actual_parity_tensors'],10);self.assertEqual(next(x for x in a['types'] if x['type_id']==17)['actual_parity_tensors'],2);self.assertEqual(next(x for x in a['types'] if x['type_id']==18)['actual_parity_tensors'],6);self.assertEqual(next(x for x in a['types'] if x['type_id']==19)['actual_parity_tensors'],3);self.assertEqual(next(x for x in a['types'] if x['type_id']==19)['reader_actual_parity_tensors'],3);self.assertEqual(next(x for x in a['types'] if x['type_id']==22)['actual_parity_tensors'],3);self.assertEqual(next(x for x in a['types'] if x['type_id']==22)['reader_actual_parity_tensors'],3);self.assertEqual((ca[18],cb[18]),(6,2));self.assertEqual((ca[22],cb[22]),(3,6))
 def test_unvalidated_actual_variants_and_runtime_gates_remain_explicit(self):
  r=audit();self.assertFalse(all(a['all_actual_tensor_parity_complete'] for a in r['artifacts']))
  self.assertTrue(any('No full Inkling2Loop' in x for x in r['remaining_gates']))
if __name__=='__main__':unittest.main()
