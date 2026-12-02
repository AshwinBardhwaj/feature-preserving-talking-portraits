import numpy as np
import pytest
from portraits.align import pose_for_phone,validate_intervals,generate_targets,read_textgrid


def test_stress_mapping_and_unknown_phone():
    assert pose_for_phone("AH0")=="open"
    assert pose_for_phone("P")=="closed"
    with pytest.raises(ValueError): pose_for_phone("spn")


def test_invalid_timing_rejected():
    with pytest.raises(ValueError): validate_intervals([dict(start=.2,end=.1,label="P")],1)
    with pytest.raises(ValueError): validate_intervals([dict(start=0,end=.5,label="P"),dict(start=.4,end=.9,label="AA")],1)
    filled=validate_intervals([dict(start=.2,end=.8,label="P")],1,True)
    assert [x["label"] for x in filled]==["","P",""]


def test_long_textgrid_parser(tmp_path):
    path=tmp_path/"test.TextGrid"
    path.write_text('item [1]:\n class = "IntervalTier"\n name = "phones"\n intervals [1]:\n xmin = 0\n xmax = 0.25\n text = "AH0"\n')
    assert read_textgrid(path)["phones"]==[dict(start=0.,end=.25,label="AH0")]


def test_bounded_blends_frame_count_and_brief_closure():
    x=np.linspace(10,40,7)
    c=np.vstack([np.column_stack((x,20+0*x)),np.column_stack((x,24+0*x)),[[10,30],[20,35],[30,35],[40,30]]])
    intervals=[dict(start=0,end=.1,label="AA0"),dict(start=.1,end=.12,label="P"),dict(start=.12,end=.4,label="IY1")]
    arrays,closures=generate_targets(intervals,c,.4)
    assert len(arrays["timestamps"])==10
    np.testing.assert_allclose(arrays["weights"].sum(axis=1),1)
    assert np.min(arrays["weights"])>=0
    closed=list(arrays["pose_names"]).index("closed")
    assert arrays["weights"][closures[0]["frame"],closed]==1
    assert abs(closures[0]["quantization_error_seconds"])<=.02+1e-8
