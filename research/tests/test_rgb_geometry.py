"""RGB-only estimates preserve pixels and refuse to certify unseen physical state."""
import unittest
import numpy as np
from snowball.rgb_geometry import crop_rgb,compare_rgb


class RGBGeometryTests(unittest.TestCase):
    def image(self):return np.random.default_rng(42).integers(0,256,(160,200,3),dtype=np.uint8)

    def test_crop_is_exact_RGB_and_bounds_are_not_silently_changed(self):
        a=self.image();b=crop_rgb(a,[10,20,60,80])
        np.testing.assert_array_equal(b,a[20:80,10:60]);b[:]=0;self.assertTrue(a.any())
        for box in [[-1,0,3,4],[0,0,201,1],[0,0,0,1],[True,0,2,2],[0.,0,2,2]]:
            with self.assertRaises(ValueError):crop_rgb(a,box)

    def test_translation_reports_relative_pixels_without_holding_or_metric_labels(self):
        import cv2
        a=self.image();b=cv2.warpAffine(a,np.float32([[1,0,3],[0,1,2]]),(a.shape[1],a.shape[0]))
        result=compare_rgb(a,b,{'selected_target':[20,20,70,70],'selected_jaw':[100,50,150,100]},
            camera_before='cam_head',camera_after='cam_head')
        for item in result['regions'].values():
            self.assertEqual(item['status'],'estimate')
            np.testing.assert_allclose(item['displacement_px'],[3,2],atol=.25)
        np.testing.assert_allclose(result['relative_motion'][0]['delta_left_minus_right_px'],[0,0],atol=.3)
        self.assertEqual(result['camera_motion'],'unresolved');self.assertEqual(result['units'],'pixels')
        self.assertIn('not object identity',result['qualification']);self.assertNotIn('held',result)

    def test_texture_loss_is_unknown_rather_than_zero_motion(self):
        a=self.image();b=np.zeros_like(a)
        result=compare_rgb(a,b,{'target':[20,20,70,70]},camera_before='head',camera_after='head')
        self.assertEqual(result['status'],'unknown');self.assertIsNone(result['regions']['target']['displacement_px'])
        blank=np.zeros_like(a)
        result=compare_rgb(blank,blank,{'target':[20,20,70,70]},camera_before='head',camera_after='head')
        self.assertEqual(result['status'],'unknown')

    def test_different_camera_or_resolution_is_not_a_cross_view_measurement(self):
        a=self.image()
        for b,camera in [(a,'wrist'),(a[:100],'head')]:
            result=compare_rgb(a,b,{'target':[20,20,70,70]},camera_before='head',camera_after=camera)
            self.assertEqual(result['status'],'unknown');self.assertFalse(result['regions'])


if __name__=='__main__':unittest.main()
