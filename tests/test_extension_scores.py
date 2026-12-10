import unittest
import numpy as np
from src.part3.extension_scores import edge_diffusion,appearance_distance


class ExtensionTests(unittest.TestCase):
    def test_constant_foreground_and_isolated_patch_remain_constant(self):
        f=np.ones((3,4,1),dtype='float32');s=np.full((3,4),.3,dtype='float32');m=np.ones((3,4),bool)
        np.testing.assert_allclose(edge_diffusion(s,f,m),s)
        m[:]=False;m[1,2]=True
        out=edge_diffusion(s,f,m)
        self.assertEqual(out[1,2],s[1,2]);self.assertEqual(np.count_nonzero(out),1)

    def test_mask_prevents_background_propagation_and_no_wraparound(self):
        f=np.ones((1,4,1),dtype='float32');s=np.array([[1.,0.,0.,0.]],dtype='float32');m=np.ones((1,4),bool)
        out=edge_diffusion(s,f,m,steps=1)
        self.assertEqual(out[0,-1],0);self.assertGreater(out[0,1],0)
        m[0,1]=False;out=edge_diffusion(s,f,m,steps=2)
        self.assertEqual(out[0,2],0);self.assertEqual(out[0,1],0)

    def test_feature_edge_reduces_diffusion(self):
        s=np.array([[1.,0.,0.]],dtype='float32');m=np.ones((1,3),bool)
        same=np.ones((1,3,1),dtype='float32');opposite=same.copy();opposite[0,0]=-1
        a=edge_diffusion(s,same,m,steps=1);b=edge_diffusion(s,opposite,m,steps=1)
        self.assertLess(b[0,1],a[0,1])

    def test_identical_matched_appearance_scores_zero(self):
        x=np.arange(32,dtype='float32').reshape(4,8)
        np.testing.assert_array_equal(appearance_distance(x,x,np.ones(8)),np.zeros(4))
        self.assertTrue((appearance_distance(x,x+1,np.ones(8))>0).all())


if __name__=='__main__':unittest.main()
