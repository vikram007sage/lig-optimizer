import unittest
from api.plan import plan

class PlannerTest(unittest.TestCase):
    def test_bad_readings(self):
        for bad in [None, [], [[10,2000,1]], [[10,2000,1], [10,2000,2]],
                    [[10,2000,1], [15,3000,False]], [[10,2000,1], [20,3000,float('inf')]],
                    [[10,2000,1], [50,2500,0]], [[10,2000,1], [55,5000,1]],
                    [[10,2000,1], [10,200,1]], [[10,2000,1], [10,3000]]]:
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                plan(bad)

    def test_simulated_batch(self):
        result=plan([[15,3400,75],[18,4300,30],[16,6900,87],[23,3900,34]])
        self.assertEqual(result['best'],30)
        self.assertEqual(len(result['points']),3)
        for power,speed in result['points']:
            self.assertTrue(5<=power<=50 and 1000<=speed<=10000)
            self.assertFalse(power>38 and speed<2200)
