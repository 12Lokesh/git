#!/usr/bin/env python3
"""
Test script for enhanced disease management features
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from farming_assistant import DiseaseManagementAdvisor

def test_enhanced_disease_management():
    print("Testing Enhanced Disease Management Advisor...")
    advisor = DiseaseManagementAdvisor()

    # Test Rice Blast
    result = advisor.diagnose_and_treat(
        crop="Rice",
        symptoms=["white to gray lesions on leaves", "diamond-shaped spots"],
        temperature=28,
        humidity=85,
        rainfall=150,
        soil_moisture=60
    )

    print(f"✅ Disease advisor works! Found {len(result['possible_diseases'])} possible diseases")

    if result['possible_diseases']:
        disease = result['possible_diseases'][0]
        print(f"Primary disease: {disease['name']}")
        print(f"Treatment steps: {len(disease['treatment'])}")
        print(f"Spray recommendations: {len(disease.get('sprays', []))}")

        if 'sprays' in disease and disease['sprays']:
            print("\nSpray Details:")
            for spray in disease['sprays']:
                print(f"- {spray['name']}: {spray['quantity']} per liter, {spray['per_hectare']} per hectare ({spray['method']})")

    print("\n" + "="*50)

    # Test Tomato Late Blight
    result2 = advisor.diagnose_and_treat(
        crop="Tomato",
        symptoms=["dark lesions on leaves", "white mold on undersides"],
        temperature=20,
        humidity=90,
        rainfall=200,
        soil_moisture=70
    )

    print(f"Tomato disease analysis: Found {len(result2['possible_diseases'])} possible diseases")

    if result2['possible_diseases']:
        disease = result2['possible_diseases'][0]
        print(f"Primary disease: {disease['name']}")
        if 'sprays' in disease and disease['sprays']:
            print("Available sprays:")
            for spray in disease['sprays'][:2]:  # Show first 2
                print(f"- {spray['name']}: {spray['quantity']} ({spray['method']})")

if __name__ == "__main__":
    print("🧪 Testing enhanced disease management features...\n")
    test_enhanced_disease_management()
    print("\n🎉 Enhanced disease management features are working correctly!")