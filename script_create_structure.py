"""
Structural Directory Provisioning Engine for Multi-Modal Medical AI Applications.
Architected to securely allocate predictable workspace layout geometries across environments.
"""
import os
import sys


def build_system_scaffolding():
    base_directory = os.path.abspath(os.path.dirname(__file__))

    target_structural_tree = [
        os.path.join(base_directory, "data", "clinical"),
        os.path.join(base_directory, "data", "ecg"),
        os.path.join(base_directory, "preprocessing"),
        os.path.join(base_directory, "feature_engineering"),
        os.path.join(base_directory, "models", "clinical_model"),
        os.path.join(base_directory, "models", "ecg_model"),
        os.path.join(base_directory, "models", "hybrid_model"),
        os.path.join(base_directory, "explainability", "shap"),
        os.path.join(base_directory, "explainability", "gradcam"),
        os.path.join(base_directory, "evaluation"),
        os.path.join(base_directory, "deployment"),
        os.path.join(base_directory, "app"),
        os.path.join(base_directory, "notebooks"),
        os.path.join(base_directory, "reports"),
        os.path.join(base_directory, "saved_models"),
        os.path.join(base_directory, "outputs"),
        os.path.join(base_directory, "tests"),
    ]

    print("[INFO] Initializing system folder tree creation routine...")
    created_directories_counter = 0

    for direct_path in target_structural_tree:
        if not os.path.exists(direct_path):
            os.makedirs(direct_path, exist_ok=True)
            print(f"[SUCCESS] Created target Node: {direct_path}")
            created_directories_counter += 1
        else:
            print(f"[EXISTING] Target Node already securely maps: {direct_path}")

    # Automated provisioning of system initialization files to allow modular relative paths
    module_markers = [
        os.path.join(base_directory, "preprocessing", "__init__.py"),
        os.path.join(base_directory, "feature_engineering", "__init__.py"),
        os.path.join(base_directory, "models", "__init__.py"),
        os.path.join(base_directory, "explainability", "__init__.py"),
        os.path.join(base_directory, "evaluation", "__init__.py"),
    ]

    for marker_file in module_markers:
        if not os.path.exists(marker_file):
            with open(marker_file, 'w', encoding='utf-8') as stream_writer:
                stream_writer.write(f'# Generated workspace internal structural initialization package hook.\n')
            print(f"[MODULE] Instantiated system mapping token package marker: {marker_file}")

    print(
        f"\n[EXECUTION SUMMARY] Environment generation loop complete. Altered {created_directories_counter} target folder paths.")


if __name__ == "__main__":
    try:
        build_system_scaffolding()
    except Exception as infrastructure_fault_error:
        print(f"[FATAL ERROR] Structural configuration phase failed: {str(infrastructure_fault_error)}")
        sys.exit(1)