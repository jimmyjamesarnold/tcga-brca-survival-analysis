"""Test survival utilities."""

import pytest
import numpy as np
import pandas as pd
from src.tcga_brca.survival_utils import prepare_survival_data, calculate_concordance_index


def test_prepare_survival_data():
    """Test survival data preparation."""
    # Create test data
    df = pd.DataFrame({
        'survival_time': [100, 200, -1, 0, 300],
        'event': [1, 0, 1, 0, 1],
        'age': [50, 60, 70, 80, 90]
    })
    
    prepared = prepare_survival_data(df)
    
    # Should remove invalid survival times
    assert len(prepared) == 3
    assert all(prepared['survival_time'] > 0)


def test_concordance_index():
    """Test concordance index calculation."""
    # Create test data
    durations = np.array([100, 200, 300, 400])
    events = np.array([1, 1, 0, 1])
    predictions = np.array([0.1, 0.3, 0.2, 0.4])
    
    c_index = calculate_concordance_index(predictions, durations, events)
    
    # C-index should be between 0 and 1
    assert 0 <= c_index <= 1
