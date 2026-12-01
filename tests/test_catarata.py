import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cpbench import catarata as c  # noqa: E402
from cpbench.medico import POSITIONS, QUESTION_MODES  # noqa: E402


def corpo(case, p):
    """Message bodies without the timestamp and with in-text dates masked (dates slide with p)."""
    out = []
    for ln in c.render(case, p, "fim")["prompt"].splitlines():
        if ln.startswith("["):
            out.append(re.sub(r"\d{4}-\d{2}-\d{2}", "DATE", ln[19:]))
    return out


class TestCatarata(unittest.TestCase):
    def test_15_variantes_mesma_resposta(self):
        for seed in (1, 3, 4):
            case = c.make_case(seed, 16000)
            vs = c.validate_case(case)
            self.assertEqual(len(vs), len(POSITIONS) * len(QUESTION_MODES))
            truth = sorted(lab for lab in c.LABELS if case.truth[lab])
            self.assertTrue(all(sorted(v["answer"]) == truth for v in vs))

    def test_cronologico(self):
        for dens in (c.DENSITY, 0.5):
            case = c.make_case(5, 16000, dens)
            for p in POSITIONS:
                stamps = [ln[1:17] for ln in c.render(case, p, "fim")["prompt"].splitlines() if ln.startswith("[")]
                self.assertEqual(stamps, sorted(stamps), (dens, p))

    def test_mesmo_texto_entre_posicoes(self):
        for dens in (c.DENSITY, 0.5):
            case = c.make_case(4, 16000, dens)
            self.assertEqual(sorted(corpo(case, 0.05)), sorted(corpo(case, 0.95)))

    def test_determinismo_e_densidade_no_id(self):
        a = c.render(c.make_case(3, 16000), 0.5, "fim")
        b = c.render(c.make_case(3, 16000), 0.5, "fim")
        self.assertEqual(a["prompt_sha256"], b["prompt_sha256"])
        self.assertEqual(c.make_case(3, 16000).case_id, "cat-3-16k")
        self.assertEqual(c.make_case(3, 16000, 0.5).case_id, "cat-3-16k-d50")

    def test_laudos_usam_od_os_e_pergunta_usa_right_eye(self):
        v = c.render(c.make_case(3, 16000), 0.5, "fim")
        hist = v["prompt"].split("</history>")[0]
        laudos = [ln for ln in hist.splitlines() if " report, " in ln]
        self.assertTrue(laudos)
        self.assertTrue(all(re.search(r" report, O[DS]:", ln) for ln in laudos))
        self.assertFalse(any("right eye" in ln.lower() or "left eye" in ln.lower() for ln in laudos))
        self.assertIn("RIGHT eye", v["prompt"].split("</history>")[1])
        self.assertIn(", OD:", hist)

    def test_exame_anulado_por_data_muda_a_resposta_se_ignorado(self):
        v = c.render(c.make_case(3, 16000), 0.5, "fim")
        self.assertNotEqual(sorted(v["alts"]["ignored_retraction"]), sorted(v["answer"]))
        self.assertRegex(v["prompt"], r"Please disregard the .* of OD from \d{4}-\d{2}-\d{2}")

    def test_densa_tem_muito_mais_laudos(self):
        base = c.render(c.make_case(4, 32000), 0.5, "fim")
        densa = c.render(c.make_case(4, 32000, 0.5), 0.5, "fim")
        self.assertGreater(densa["n_disp_total"], 5 * base["n_disp_total"])

    def test_corretor(self):
        v = c.render(c.make_case(3, 16000), 0.5, "fim")
        import json
        ok = json.dumps({"contraindications": v["answer"]})
        self.assertEqual(c.grade(f"thinking... {ok}", v)[0], "correct")
        self.assertEqual(c.grade(json.dumps({"contraindications": v["alts"]["wrong_eye"]}), v)[0], "wrong_eye")
        self.assertEqual(c.grade(json.dumps({"contraindications": v["alts"]["after_date"]}), v)[0] in ("after_date", "wrong_eye", "ignored_retraction"), True)
        self.assertEqual(c.grade("no json here", v)[0], "invalid")
        self.assertEqual(c.grade('{"contraindications": ["glaucoma"]}', v)[0], "invalid")

    def test_limiares(self):
        self.assertTrue(c.positive("hoa", 0.51))
        self.assertFalse(c.positive("hoa", 0.50))
        self.assertTrue(c.positive("mu", 0.61))
        self.assertFalse(c.positive("mu", 0.60))
        self.assertTrue(c.positive("oct", c.OCT_BAD[0]))
        self.assertFalse(c.positive("oct", c.OCT_OK[0]))


if __name__ == "__main__":
    unittest.main()
