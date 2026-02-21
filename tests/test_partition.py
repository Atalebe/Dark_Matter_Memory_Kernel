import numpy as np
from dmmk.partition import DomainPartition

def test_domain_ids_in_range():
    part = DomainPartition(box_size_mpc=100.0, n_div=4)
    pos = np.array([[0.1, 0.1, 0.1], [99.9, 99.9, 99.9], [25.0, 50.0, 75.0]])
    ids = part.domain_ids(pos)
    assert ids.min() >= 0
    assert ids.max() < 4**3
