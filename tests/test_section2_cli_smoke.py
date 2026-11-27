"""End-to-end smoke test for all Section 2 CLI components on the tiny demo data."""
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"


def run_cli(db_path, *args):
    env = os.environ.copy()
                                                                                      
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "src.assistant", "--db", str(db_path), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, (
        f"CLI command failed: {' '.join(args)}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return result.stdout


def parse_json_output(stdout):
                                                                              
    start = stdout.find("{")
    assert start >= 0, f"No JSON object in CLI output:\n{stdout}"
    return json.loads(stdout[start:])


def test_all_section2_cli_components_are_connected(tmp_path):
    db_path = tmp_path / "section2_smoke.db"

                                                                              
    build_output = run_cli(
        db_path,
        "build",
        "--products", str(DEMO / "products.csv"),
        "--comments", str(DEMO / "comments.csv"),
    )
    assert db_path.is_file(), build_output

                           
    search = parse_json_output(
        run_cli(db_path, "search", "برس ریمل زیر ۱۰ هزار تومان")
    )
    assert search["نتایج"], "Search returned no demo products"
    assert "فیلترها" in search

                                          
    qa = parse_json_output(
        run_cli(db_path, "ask", "252058", "ایرادهای پرتکرار چیست؟")
    )
    assert qa["شواهد"], "Review Q&A returned no evidence"
    assert qa["روش بازیابی"] in {
        "hybrid_rag", "aspect_fallback", "lexical_fallback"
    }

                            
    comparison = parse_json_output(
        run_cli(db_path, "compare", "252058", "3331597")
    )
    assert len(comparison["محصولات"]) == 2
    assert "مقایسه معیارها" in comparison
    assert "شواهد مزایا و معایب" in comparison

                                    
    manager = parse_json_output(
        run_cli(db_path, "manager", "برس‌ها و تجهیزات آرایشی")
    )
    assert manager["پوشش"]["products"] > 0
    assert "برندها" in manager
    assert "شکایت‌ها در فیلد معایب" in manager

    print("Section 2 CLI smoke test passed: build, search, ask, compare, manager")
