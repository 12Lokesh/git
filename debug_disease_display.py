#!/usr/bin/env python3
"""
Debug script for disease management display issue
"""

from farming_assistant import DiseaseManagementAdvisor
import pandas as pd

def test_disease_display():
    print("🔍 Testing Disease Management Display Issue")
    print("=" * 50)

    advisor = DiseaseManagementAdvisor()

    # Test 1: Rice with matching symptoms
    print("\n📋 Test 1: Rice with 'white to gray lesions on leaves'")
    symptoms = ['white to gray lesions on leaves']
    result = advisor.diagnose_and_treat('Rice', symptoms, 28, 85, 150, 60)

    print(f"✅ Found {len(result['possible_diseases'])} diseases")
    print(f"📝 Reported symptoms: {result['reported_symptoms']}")

    if result['possible_diseases']:
        disease = result['possible_diseases'][0]
        print(f"🏥 Disease: {disease['name']}")
        print(f"🎯 Confidence: {disease['confidence']}")
        print(f"💊 Has sprays: {'sprays' in disease}")

        if 'sprays' in disease and disease['sprays']:
            print(f"🧪 Number of sprays: {len(disease['sprays'])}")
            print("\n📊 Spray Data:")
            spray_df = pd.DataFrame(disease['sprays'])
            print(spray_df.to_string(index=False))
        else:
            print("❌ No sprays found in disease data")

    # Test 2: Check what happens in Streamlit-like conditions
    print("\n📋 Test 2: Simulating Streamlit app logic")
    disease_data = result  # This is what would be passed to the display

    if disease_data:
        print("✅ disease_data exists")
        if disease_data['possible_diseases']:
            print(f"✅ Has {len(disease_data['possible_diseases'])} possible diseases")
            for disease in disease_data['possible_diseases']:
                print(f"   Disease: {disease['name']}")
                if 'sprays' in disease and disease['sprays']:
                    print(f"   ✅ Has {len(disease['sprays'])} sprays")
                    spray_df = pd.DataFrame(disease['sprays'])
                    print("   📊 Spray DataFrame:")
                    print(spray_df.to_string(index=False))
                else:
                    print("   ❌ No sprays in this disease")
        else:
            print("❌ No possible diseases")
    else:
        print("❌ disease_data is None")

if __name__ == "__main__":
    test_disease_display()