import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_project_folders_exist():
    for name in ["router", "models", "evaluation", "data", "api", "tests", "reports"]:
        assert os.path.isdir(os.path.join(ROOT, name)), name


def test_core_files_exist():
    for name in ["requirements.txt", ".env.example", "README.md", ".gitignore"]:
        assert os.path.isfile(os.path.join(ROOT, name)), name
