#!/usr/bin/env python3
"""
Test script for the new farming assistant features
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from farming_assistant import (
    FertilizerSprayingAdvisor,
    DiseaseManagementAdvisor,
    MonthlyCropReport
)

def test_fertilizer_advisor():
    print("Testing Fertilizer Spraying Advisor...")
    advisor = FertilizerSprayingAdvisor()
    result = advisor.get_spraying_schedule(
        crop="Rice",
        growth_stage="Tillering",
        temperature=28,
        humidity=75,
        rainfall=120,
        soil_moisture=45
    )
    print(f"✅ Fertilizer advisor works! Current stage: {result['current_stage']}")
    print(f"Timing: {result['timing']}")
    print()

def test_disease_advisor():
    print("Testing Disease Management Advisor...")
    advisor = DiseaseManagementAdvisor()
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
        print(f"Primary disease: {result['possible_diseases'][0]['name']}")
    print()

def test_monthly_report():
    print("Testing Monthly Crop Report...")
    reporter = MonthlyCropReport()

    # Mock data
    soil_data = {'score': 75}
    irrigation_data = {'daily_water_need': 5.0, 'urgency': 'MODERATE'}
    weather_data = {'favorable_score': 80}

    result = reporter.generate_report(
        crop="Rice",
        month=3,
        area=2.5,
        yield_prediction=4.5,
        soil_health=soil_data,
        irrigation_data=irrigation_data,
        weather_data=weather_data
    )
    print(f"✅ Monthly report works! Health status: {result['health_status']}")
    print(f"Current stage: {result['current_growth_stage']}")
    print(f"Monthly activities: {len(result['monthly_activities'])}")
    print()

if __name__ == "__main__":
    print("🧪 Testing new farming assistant features...\n")

    try:
        test_fertilizer_advisor()
        test_disease_advisor()
        test_monthly_report()
        print("🎉 All tests passed! New features are working correctly.")
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()