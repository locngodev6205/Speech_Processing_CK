"""Unit fixtures exercise contracts. Experiment metrics use only the real corpus."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from sklearn.model_selection import GroupKFold

from src import dataset, evaluation, recognition
from src.feature_extraction import delta, mfcc
from src.hmm_model import fit_one
from src.preprocessing import read_wav, segment

CFG = json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text())


class BT4Tests(unittest.TestCase):
    def test_label_docx_unicode_and_name_mapping(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            doc=root/"TextLabels.docx"
            with ZipFile(doc,"w") as z:
                z.writestr("word/document.xml", """<d><p><t>VC001</t></p><p><t>Chủ</t></p>
                    <p><t>VC052</t></p><p><t>Thổ địa</t></p></d>""")
            words=dataset.vocabulary(doc)
            (root/"X52.WAV").touch()
            self.assertEqual(words,{"VC001":"Chủ","VC052":"Thổ địa"})
            self.assertEqual(list(dataset.discover(root,words))[0].code,"VC052")
            self.assertFalse(list(dataset.discover(root,words,infer_labels=False))[0].code)

    def test_framing_and_internal_unvoiced_gap(self):
        t=np.arange(16000)/16000
        x=.08*np.sin(2*np.pi*157*t)*((t>=.2)&(t<=.75))
        x+=.6*np.sin(2*np.pi*191*t)*(((t>=.24)&(t<=.34))|((t>=.56)&(t<=.71)))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"word.wav"
            wavfile.write(path,16000,(x*32767).astype(np.int16))
            s=segment(read_wav(path,16000),CFG)
        self.assertLessEqual(s.bounds[0],3200)
        self.assertGreaterEqual(s.bounds[1],12000)
        self.assertEqual(s.frames.shape[1],400)
        np.testing.assert_equal(np.diff(s.starts),160)
        f=mfcc(s,CFG)
        self.assertEqual(f.shape,(len(s.frames),39))
        np.testing.assert_allclose(f[:,13:26],delta(f[:,:13],2))
        np.testing.assert_allclose(f[:,26:],delta(f[:,13:26],2))
        np.testing.assert_equal(delta(np.ones((5,13)),2),0)

    def test_fold_speakers(self):
        groups=np.repeat(list("ABCDEFGHIJKLMNOPQRST"),52)
        for a,b in GroupKFold(5).split(groups,groups=groups):
            self.assertEqual((len(a),len(b)),(832,208))
            self.assertFalse(set(groups[a]) & set(groups[b]))

    def test_forward_and_bundle(self):
        rng=np.random.default_rng(4)
        seq=[rng.normal(size=(24+i,39)) for i in range(4)]
        second=[x+0.3 for x in seq]
        words={"VC001":"Chủ","VC052":"Thổ địa"}
        models={c:fit_one(x,39,3,2,dict(CFG,max_iter=5),2)[0]
                for c,x in zip(words,(seq,second))}
        expected=np.array([[m.score(x) for m in models.values()] for x in seq])
        np.testing.assert_allclose(recognition.scores(seq,models),expected)
        with TemporaryDirectory() as tmp:
            path=recognition.save(Path(tmp),models,dict(vocabulary=words,states=3,mixtures=2,
                                                        config=CFG))
            _,loaded=recognition.load(path)
            actual=recognition.scores(seq,loaded)
            np.testing.assert_allclose(actual,expected)
            rec=dataset.Recording(path,"some.wav","","")
            rows=list(evaluation.prediction_rows([rec],words,actual[:1]))
            result=evaluation.report(Path(tmp),"test",rows,words,actual[:1])
            self.assertIsNone(result["accuracy"])
            self.assertFalse((Path(tmp)/"test_confusion.csv").exists())


if __name__=="__main__":
    unittest.main()
