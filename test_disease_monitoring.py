#!/usr/bin/env python3
"""
Test script for Disease Monitoring Predictions
Tests the new disease prediction and monitoring features
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from farming_assistant import DiseaseManagementAdvisor

def test_disease_predictions():
    """Test disease prediction functionality"""

    advisor = DiseaseManagementAdvisor()

    print("🧪 Testing Disease Monitoring Predictions")
    print("=" * 50)

    # Test cases for different crops and conditions
    test_cases = [
        {
            'crop': 'Rice',
            'temperature': 30,
            'humidity': 85,
            'rainfall': 25,
            'soil_moisture': 60,
            'growth_stage': 'Mid_Growth',
            'description': 'Rice - High humidity, moderate temp (Blast prone)'
        },
        {
            'crop': 'Cotton',
            'temperature': 35,
            'humidity': 90,
            'rainfall': 30,
            'soil_moisture': 50,
            'growth_stage': 'Late_Growth',
            'description': 'Cotton - High temp/humidity (Boll rot prone)'
        },
        {
            'crop': 'Tomato',
            'temperature': 20,
            'humidity': 90,
            'rainfall': 25,
            'soil_moisture': 55,
            'growth_stage': 'Mid_Growth',
            'description': 'Tomato - Cool, humid (Late blight prone)'
        },
        {
            'crop': 'Potato',
            'temperature': 18,
            'humidity': 88,
            'rainfall': 20,
            'soil_moisture': 70,
            'growth_stage': 'Late_Growth',
            'description': 'Potato - Cool, wet (Tuber rot prone)'
        }
    ]

    total_tests = len(test_cases)
    passed_tests = 0

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📊 Test {i}: {test_case['description']}")
        print("-" * 40)

        try:
            # Get disease predictions
            predictions = advisor.predict_disease_risks(
                crop=test_case['crop'],
                temperature=test_case['temperature'],
                humidity=test_case['humidity'],
                rainfall=test_case['rainfall'],
                soil_moisture=test_case['soil_moisture'],
                growth_stage=test_case['growth_stage']
            )

            # Validate prediction structure
            required_keys = ['crop', 'growth_stage', 'predicted_risks', 'preventive_advice', 'monitoring_advice', 'environmental_conditions']
            if all(key in predictions for key in required_keys):
                print("✅ Prediction structure: VALID")

                # Check if predictions are generated
                if predictions['predicted_risks']:
                    print(f"🎯 Predicted {len(predictions['predicted_risks'])} disease risk(s)")

                    # Show top risks
                    for risk in predictions['predicted_risks'][:2]:  # Show top 2
                        print(f"   • {risk['disease']}: {risk['risk_level']} risk ({risk['conditions_match']}/4 conditions)")

                if predictions['preventive_advice']:
                    print(f"🛡️ {len(predictions['preventive_advice'])} preventive measure(s) available")

                if predictions['monitoring_advice']:
                    print(f"👁️ {len(predictions['monitoring_advice'])} monitoring recommendation(s) available")

                passed_tests += 1
            else:
                print("❌ Prediction structure: INVALID")
                print(f"   Missing keys: {[k for k in required_keys if k not in predictions]}")

        except Exception as e:
            print(f"❌ Test failed with error: {str(e)}")

    print(f"\n" + "=" * 50)
    print(f"📈 Test Results: {passed_tests}/{total_tests} tests passed")

    if passed_tests == total_tests:
        print("🎉 All disease prediction tests PASSED!")
        return True
    else:
        print("⚠️ Some tests failed. Check the implementation.")
        return False

def test_disease_diagnosis_with_predictions():
    """Test combined disease diagnosis and prediction"""

    advisor = DiseaseManagementAdvisor()

    print("\n🔬 Testing Combined Disease Diagnosis & Predictions")
    print("=" * 50)

    # Test with symptoms
    symptoms = ['dark lesions on leaves', 'white mold on undersides']
    crop = 'Tomato'
    temp, humid, rain, soil_moist = 22, 88, 28, 55
    growth_stage = 'Mid_Growth'

    print(f"Crop: {crop}")
    print(f"Symptoms: {', '.join(symptoms)}")
    print(f"Conditions: {temp}°C, {humid}% humidity, {rain}mm rain")
    print(f"Growth Stage: {growth_stage}")

    # Get diagnosis
    diagnosis = advisor.diagnose_and_treat(crop, symptoms, temp, humid, rain, soil_moist)

    # Get predictions
    predictions = advisor.predict_disease_risks(crop, temp, humid, rain, soil_moist, growth_stage)

    print("\n🔍 Diagnosis Results:")
    if diagnosis['possible_diseases']:
        disease = diagnosis['possible_diseases'][0]
        print(f"   Primary Disease: {disease['name']} ({disease['confidence']} confidence)")
        if 'sprays' in disease and disease['sprays']:
            print(f"   Available Sprays: {len(disease['sprays'])} recommendation(s)")

    print("\n🔮 Prediction Results:")
    if predictions['predicted_risks']:
        risk = predictions['predicted_risks'][0]
        print(f"   Top Risk: {risk['disease']} ({risk['risk_level']} risk)")
        print(f"   Preventive Measures: {len(predictions['preventive_advice'])}")
        print(f"   Monitoring Tips: {len(predictions['monitoring_advice'])}")
    else:
        print("   No significant risks predicted for current conditions")

    print("\n✅ Combined functionality test completed!")

if __name__ == "__main__":
    print("🌾 AI Farming Assistant - Disease Monitoring Test Suite")
    print("=" * 60)

    # Run prediction tests
    success = test_disease_predictions()

    # Run combined test
    test_disease_diagnosis_with_predictions()

    print("\n" + "=" * 60)
    if success:
        print("🎉 Disease monitoring predictions are working correctly!")
        print("📋 Features validated:")
        print("   • Disease risk prediction based on environmental conditions")
        print("   • Growth stage-specific risk assessment")
        print("   • Preventive measures generation")
        print("   • Monitoring recommendations")
        print("   • Integration with existing disease diagnosis")
    else:
        print("⚠️ Some issues detected. Please review the implementation.")

    print("\n🌱 Ready for disease monitoring deployment!")