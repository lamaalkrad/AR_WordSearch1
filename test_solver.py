import unittest
from ar_wordsearch.vision import *
from pathlib import Path

class Tests(unittest.TestCase):
    def test_examples(self):
        words = Path('words.txt').read_text().split()
        truth = Path('truth.txt').read_text(encoding='utf-8-sig').splitlines()
        for f,ref in zip(sorted(Path('examples').glob('*')),truth):
            g = cv.imread(str(f),0)
            for k in range(4):
                im = np.ascontiguousarray(np.rot90(g,k))
                q,r,c,s,h = solve(im,*detect(im),words)
                self.assertEqual(''.join(ABC[i] for i in s.argmax(1)),''.join(ref.split()))
                self.assertEqual([w for w in h if h[w]],words[:-1])
                self.assertEqual(len(cell_map(q,r,c,candidates(s))[0]['neighbors']),3)

    def test_blank(self):
        im = np.full((500,500),255,np.uint8)
        cv.rectangle(im,(30,30),(450,450),0,4)
        self.assertIsNone(detect(im))

    def test_search(self):
        top = [[(ch,.95)] for ch in 'ABABAX']
        h = search(top,2,3,['ABA','AXB','ABX','BA','XYZ'])
        self.assertEqual(len(h['ABA']),1)
        self.assertGreater(len(h['BA']),1)
        self.assertFalse(h['XYZ'])
        top[1] = [('P',.71),('B',.69)]
        self.assertTrue(search(top,2,3,['ABA'])['ABA'][0]['uncertain'])

if __name__=='__main__':
    unittest.main()
