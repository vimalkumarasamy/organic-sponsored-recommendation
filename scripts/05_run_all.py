"""
Master script: Run entire pipeline end-to-end.

Executes:
1. Data generation & EDA
2. Model training
3. Auction analysis
4. Architecture diagrams
"""

import subprocess
import sys
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def run_script(script_name, description):
    """Run a Python script and handle errors."""
    print(f"\n{'='*70}")
    print(f"Running: {description}")
    print(f"{'='*70}")

    try:
        result = subprocess.run([sys.executable, script_name], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error running {script_name}: {e}")
        return False


def main():
    print("\n" + "="*70)
    print("ORGANIC & SPONSORED RECOMMENDATION SYSTEM")
    print("Complete End-to-End Pipeline")
    print("="*70)

    scripts = [
        ('01_generate_and_eda.py', 'Data Generation & EDA'),
        ('02_train_models.py', 'Model Training'),
        ('03_auction_analysis.py', 'Auction Analysis'),
        ('04_create_architecture.py', 'Architecture Diagrams'),
    ]

    results = []
    for script, desc in scripts:
        success = run_script(script, desc)
        results.append((desc, success))

    # Summary
    print("\n" + "="*70)
    print("PIPELINE EXECUTION SUMMARY")
    print("="*70)
    for desc, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{status}: {desc}")

    all_passed = all(success for _, success in results)
    if all_passed:
        print("\n✅ All steps completed successfully!")
        print("\nGenerated outputs in 'outputs/' directory:")
        print("  - Data files (CSV)")
        print("  - Analysis plots (PNG)")
        print("  - Architecture diagrams (PNG)")
        print("  - Summary reports (MD)")
        print("\nReview the complete results in README_WORKFLOW.md")
    else:
        print("\n❌ Some steps failed. Please check error messages above.")
        sys.exit(1)

    print("\n" + "="*70)


if __name__ == '__main__':
    main()
