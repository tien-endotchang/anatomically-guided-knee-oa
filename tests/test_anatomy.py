import unittest

import numpy as np
from kneeoa.explainability.figures import STRATA, validate_cases
from kneeoa.explainability.geometry import masks_from_distances, project_maps


class AnatomyTests(unittest.TestCase):
    def test_jsn_priority_and_side(self):
        # OS within 4 mm takes priority, but the expansion cannot take JSN.
        d = np.full((4,6),10.)
        d[0] = [4,5,6,5,4,1]
        d[2,3:5] = [3,4]
        d[1,5] = 6
        b = np.full((2,6),3.)
        b[0,:2] = 2
        m = masks_from_distances(d,b,np.arange(6)==5)
        np.testing.assert_array_equal(m.sum(0),1)
        np.testing.assert_array_equal(m.argmax(0),[0,4,0,2,0,1])

    def test_overlap_mirror_and_zero_head(self):
        boxes = [((0,0),(2,2)),((1,0),(3,2))]
        count = np.array([[1,2,1]]*2,dtype=np.uint8)
        geometry = (None,boxes,count,*np.nonzero(count),None,None)
        x = np.zeros((2,2,2,2),np.float32)
        x[0,:,:,0] = 1
        np.testing.assert_allclose(project_maps(x,False,geometry)[:,0],[1,.5,0]*2)
        np.testing.assert_allclose(project_maps(x,True,geometry)[:,0],[0,.5,1]*2)
        np.testing.assert_array_equal(project_maps(x,True,geometry)[:,1],0)

    def test_fixed_examples(self):
        ids = [str(i)+'_R' for i in range(9)]
        grades = np.array(STRATA)
        self.assertEqual(validate_cases(ids,ids,grades[:,0],grades[:,1:]),list(range(9)))
        with self.assertRaises(ValueError):
            validate_cases(ids[::-1],ids,grades[:,0],grades[:,1:])
