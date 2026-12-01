"""Demo errors stay visible and recover without caching a failed prediction."""
from pathlib import Path

import numpy as np
import pytest

st = pytest.importorskip('streamlit')
pytest.importorskip('torch')
from streamlit.testing.v1 import AppTest
from tools import merit_demo as demo


def test_missing_checkpoint_names_required_file(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, 'ROOT', tmp_path)
    with pytest.raises(FileNotFoundError, match='epoch-0 checkpoint:.*last.pt'):
        demo.load_model({'checkpoint': 'last.pt', 'epoch': 0})


def test_prediction_recovers_after_checkpoint_error(monkeypatch):
    st.cache_data.clear()
    st.cache_resource.clear()
    selection = {'id': 'test-epoch0', 'label': 'Epoch 0', 'epoch': 0, 'history': None}
    monkeypatch.setattr(demo, 'models', lambda: [selection])
    monkeypatch.setattr(demo, 'model_report', lambda _: None)
    monkeypatch.setattr(demo, 'cases', lambda _: [
        {'case_id': 'test-case', 'ct': Path('ct.nii.gz'), 'mask': Path('gt.nii.gz')}
    ])
    monkeypatch.setattr(demo, 'view_case', lambda *_: (
        np.zeros((3, 4, 4), dtype=np.float32),
        np.zeros((3, 4, 4), dtype=bool), 0.0, 1.0,
    ))
    monkeypatch.setattr(demo, 'cache_file', lambda *_: Path('missing-test-prediction.npy'))
    calls = []

    def load(_):
        calls.append('load')
        if len(calls) == 1:
            raise FileNotFoundError('Missing epoch-0 checkpoint: last.pt')
        return object(), {}

    monkeypatch.setattr(demo, 'load_model', load)
    monkeypatch.setattr(demo, 'predict', lambda *_: np.full((4, 4), 0.75))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'scripts/demo_merit.py'))
    try:
        app.run(timeout=30)
        assert not app.exception
        assert len(app.error) == 1
        assert 'Missing epoch-0 checkpoint' in app.error[0].value
        app.button(key='retry_prediction').click().run(timeout=30)
        assert not app.exception
        assert not app.error
        assert calls == ['load', 'load']
        assert any(metric.label == 'Predicted pixels' for metric in app.metric)
    finally:
        st.cache_data.clear()
        st.cache_resource.clear()
