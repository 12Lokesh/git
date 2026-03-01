#!/usr/bin/env python
"""Test script to debug the farming assistant"""

import sys
print(f"Python: {sys.version}")
print(f"Path: {sys.executable}")

print("\n1. Testing imports...")
try:
    import streamlit as st
    print("   OK: streamlit")
except Exception as e:
    print(f"   ERROR streamlit: {e}")
    sys.exit(1)

try:
    import numpy as np
    print("   OK: numpy")
except Exception as e:
    print(f"   ERROR numpy: {e}")
    sys.exit(1)

try:
    import pandas as pd
    print("   OK: pandas")
except Exception as e:
    print(f"   ERROR pandas: {e}")
    sys.exit(1)

try:
    from farming_assistant import CropRecommendationSystem
    print("   OK: farming_assistant")
except Exception as e:
    print(f"   ERROR farming_assistant: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n2. Testing basic functionality...")
try:
    crop_system = CropRecommendationSystem()
    print("   OK: CropRecommendationSystem initialized")
except Exception as e:
    print(f"   ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n3. All tests passed! App is ready.")
print("   Run: streamlit run app.py")
