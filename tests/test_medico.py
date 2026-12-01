import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cpbench.grader import grade  # noqa: E402
from cpbench.medico import DRUGS, POSITIONS, QUESTION_MODES, make_case, render, validate_case  # noqa: E402


class TestGerador(unittest.TestCase):
    def test_15_variantes_mesmo_gabarito_e_posicao(self):
        for seed in (1, 2, 3):
            case = make_case(seed, 16000)
            vs = validate_case(case)
            self.assertEqual(len(vs), len(POSITIONS) * len(QUESTION_MODES))

    def test_historico_sempre_cronologico(self):
        case = make_case(7, 16000)
        for p in POSITIONS:
            v = render(case, p, "fim")
            stamps = [ln[1:17] for ln in v["prompt"].splitlines() if ln.startswith("[")]
            self.assertEqual(stamps, sorted(stamps), p)

    def test_preenchimento_identico_entre_posicoes(self):
        case = make_case(11, 16000)
        def corpo(p):
            return [ln[19:] for ln in render(case, p, "fim")["prompt"].splitlines() if ln.startswith("[")]
        a, b = corpo(0.05), corpo(0.95)
        self.assertEqual(sorted(a), sorted(b))

    def test_determinismo(self):
        self.assertEqual(render(make_case(5, 16000), 0.5, "fim")["prompt_sha256"],
                         render(make_case(5, 16000), 0.5, "fim")["prompt_sha256"])

    def test_nenhum_colirio_no_preenchimento(self):
        case = make_case(3, 32000)
        txt = " ".join(t for ex in case.fillers + case.gap for _, t in ex).lower()
        for d in case.drugs.values():
            self.assertNotIn(d, txt)


class TestDensidade(unittest.TestCase):
    # Hashes of the prompts used in the pilot of 2026-11-30 and 2026-12-01 (generator v0.1).
    V01 = {
        (1, 32000, 0.05, "fim"): "fd188ac2cee0671a3a5ee9ef860102c8677a4f7f1d5509aea8c1ee3a4cb3013c",
        (1, 32000, 0.50, "inicio"): "8a58240ece7aef084d43087af335f7339e0905a45c430ff0a401d9ed096d4f97",
        (1, 32000, 0.95, "ambos"): "7d40212c15f9c00579284e7d93b0508a4083889c331cceb57f4d8b14344d777f",
        (4, 16000, 0.25, "fim"): "3836514bb03a83005fd0f5914979b68747ae0c3ae8c35b0e7edda80fc93c1dcd",
    }

    def test_baixa_identica_a_v01(self):
        for (seed, tok, p, q), h in self.V01.items():
            self.assertEqual(render(make_case(seed, tok), p, q)["prompt_sha256"], h)
            self.assertEqual(render(make_case(seed, tok, "baixa"), p, q)["prompt_sha256"], h)

    # Hashes of the `alta` density prompts used in the pilots of 2026-12-01 (generator v0.2).
    V02 = {
        (1, 32000, 0.50, "fim"): "99e2e19d18d3f475d6478da4464e0dc1e1adb9426d406f02f2a101951db2e2f4",
        (2, 32000, 0.95, "inicio"): "fbf6abe83136b2d6183b612fab23c7242fa4cd4b9886f1c4a06ed86977602112",
        (3, 128000, 0.25, "fim"): "b811bed2e67e72f1bb1b5b5951b3f82e7d18fffe12a7b983d93aaba0c3f60dcb",
    }

    def test_alta_identica_a_v02(self):
        for (seed, tok, p, q), h in self.V02.items():
            self.assertEqual(render(make_case(seed, tok, "alta"), p, q)["prompt_sha256"], h)

    def test_explicita_mesmos_eventos_e_redacao_sem_ambiguidade(self):
        alta, exp = make_case(4, 32000, "alta"), make_case(4, 32000, "explicita")
        self.assertEqual(alta.med, exp.med)
        vs = validate_case(exp)
        self.assertEqual({v["answer"] for v in vs}, {exp.drugs["correct"]})
        v = render(exp, 0.5, "fim")
        self.assertIn("stop your current drop and switch to " + exp.drugs["correct"], v["prompt"])
        self.assertIn("each eye is on one glaucoma eye drop at a time", v["prompt"])
        self.assertEqual(v["case_id"], "med-4-32k-explicita")
        self.assertNotIn("each eye is on one glaucoma eye drop at a time", render(alta, 0.5, "fim")["prompt"])

    def test_alta_valida_15_variantes(self):
        for seed in (1, 2, 3):
            case = make_case(seed, 16000, "alta")
            vs = validate_case(case)
            self.assertEqual({v["answer"] for v in vs}, {case.drugs["correct"]})
            self.assertTrue(case.med)

    def test_alta_colirios_dispersos_fora_do_bloco(self):
        case = make_case(2, 32000, "alta")
        self.assertFalse(set(case.disp_kinds) & set(case.drugs.values()))
        self.assertGreaterEqual(len(case.med), 15)
        self.assertIn("right", set(case.disp_kinds.values()))

    def test_alta_eventos_antes_e_depois_no_meio(self):
        case = make_case(2, 32000, "alta")
        v = render(case, 0.5, "fim")
        self.assertGreater(v["n_disp_antes"], 0)
        self.assertLess(v["n_disp_antes"], v["n_disp_total"])
        self.assertIn("previous_right", v["extra_roles"].values())
        # at position 5% almost nothing comes before the block: the previous eye drop may not exist
        self.assertTrue(set(render(case, 0.05, "fim")["extra_roles"].values()) <= {
            "previous_right", "superseded", "disp_after_date", "disp_right_mixed", "disp_wrong_eye", "disp_not_started"})

    def test_alta_cronologico_e_mesmo_texto_entre_posicoes(self):
        case = make_case(9, 16000, "alta")
        def corpo(p):
            return [ln[19:] for ln in render(case, p, "fim")["prompt"].splitlines() if ln.startswith("[")]
        for p in POSITIONS:
            stamps = [ln[1:17] for ln in render(case, p, "fim")["prompt"].splitlines() if ln.startswith("[")]
            self.assertEqual(stamps, sorted(stamps), p)
        self.assertEqual(sorted(corpo(0.05)), sorted(corpo(0.95)))

    def test_alta_tem_mais_colirios_no_texto(self):
        baixa = render(make_case(3, 32000), 0.5, "fim")["prompt"]
        alta = render(make_case(3, 32000, "alta"), 0.5, "fim")["prompt"]
        conta = lambda txt: sum(txt.count(d) for d in DRUGS)
        self.assertGreater(conta(alta), conta(baixa) + 20)


class TestCorretor(unittest.TestCase):
    drugs = {"correct": "timolol", "wrong_eye": "latanoprost", "not_started": "netarsudil", "after_date": "dorzolamide"}

    def test_categorias(self):
        self.assertEqual(grade('{"drug": "timolol"}', self.drugs)[0], "correct")
        self.assertEqual(grade('{"drug": "Latanoprost 0.005%"}', self.drugs)[0], "wrong_eye")
        self.assertEqual(grade('pensando... {"drug": "netarsudil"}', self.drugs)[0], "not_started")
        self.assertEqual(grade('{"drug": "dorzolamide"}', self.drugs)[0], "after_date")
        self.assertEqual(grade('{"drug": "brimonidine"}', self.drugs)[0], "other_drug")
        self.assertEqual(grade("nao sei", self.drugs)[0], "invalid")
        self.assertEqual(grade('{\n"drug": "unknown"\n}', self.drugs)[0], "unknown")

    def test_papeis_dispersos(self):
        extra = {"brimonidine": "superseded", "bimatoprost": "disp_wrong_eye"}
        self.assertEqual(grade('{"drug": "brimonidine"}', self.drugs, extra)[0], "superseded")
        self.assertEqual(grade('{"drug": "bimatoprost"}', self.drugs, extra)[0], "disp_wrong_eye")
        self.assertEqual(grade('{"drug": "pilocarpine"}', self.drugs, extra)[0], "other_drug")
        self.assertEqual(grade('{"drug": "timolol"}', self.drugs, extra)[0], "correct")

    def test_ultimo_json_vence(self):
        self.assertEqual(grade('{"drug": "latanoprost"} ... final: {"drug": "timolol"}', self.drugs)[0], "correct")


if __name__ == "__main__":
    unittest.main()
