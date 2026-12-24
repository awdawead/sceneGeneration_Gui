import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scenario_03.data_conversion import convert_simulation as sim
from scenario_03.domain import ScenarioThreeDomain


class ConversionTest(unittest.TestCase):
    def test_partial(self):
        with tempfile.TemporaryDirectory(dir=sim.ROOT) as d:
            root = Path(d)
            tr = root / "轨迹"
            det = root / "探测"
            tr.mkdir()
            det.mkdir()
            catalog = sim.ROOT / "data/proxy/position_catalog.csv"
            points = [p["longitude"]+"_"+p["latitude"] for p in sim.records(catalog)]
            for indices in [(0,0,0),(0,1,0),(0,1,2),(0,1,3),(0,1,4),(0,1,5)]:
                name = "_".join(points[i] for i in indices)
                folder = tr/name
                folder.mkdir()
                for i in range(1,4):
                    t = "35:03" if indices[-1]==4 and i==3 else "35:00"
                    (folder/f"UUV_{i}.csv").write_text(
                        "仿真时间,速度\n"+"".join(f"2026-01-01 10:{time},{v}\n" for time,v in
                        [("00:00",0),("00:03",2),("00:06",0),("01:00",2),(t,0.01),("35:15",0)]),encoding="gbk")
                if indices[-1]!=5:
                    rounded = "_".join(f"{float(v):.4f}" for v in name.split("_"))
                    (det/f"任务_A_{rounded}.csv").write_text("仿真时间,源Id,目标Id\n"+
                        "".join(f"117,{j%3+1},{j}\n" for j in range(1,6))+
                        "120,1,1\n"+("2101" if indices[-1]==3 else "120")+",2,6\n",encoding="utf8")
            with patch.object(sim,"ROOT",root):
                import shutil
                (root/"data/proxy").mkdir(parents=True)
                shutil.copy(catalog,root/"data/proxy")
                cfg = dict(input_dir=d,stop_speed=.02,min_stop_seconds=9)
                out = sim.convert(dict(cfg,position_catalog_path=str(catalog)))
                auto = sim.convert(cfg)
                zero = sim.convert(dict(cfg,missing_detection="zero"))
            small = ScenarioThreeDomain(auto/"decision_space_config.json")
            self.assertEqual(len(small.positions),6)
            self.assertFalse(small.is_valid_state((0,1,6)))
            self.assertEqual(ScenarioThreeDomain(zero/"decision_space_config.json").label((0,1,5)),0)
            self.assertNotIn((0,1,5),small.neighbors((0,1,4)))
            self.assertEqual(small.neighbors((0,1,4)),((0,1,3),))
            self.assertEqual(len(small.state_labels),3)
            from scenario_03.rl_boundary.search_boundary import search
            from scenario_03.seed_filling.search import fill
            cfg_path = root/"search.json"
            sim.dump(cfg_path, {"decision_space_path":str(auto/"decision_space.csv"),"decision_space_config_path":str(auto/"decision_space_config.json")})
            for target in (0,1):
                result = search(sim.ROOT/"assets/models/dqn_best.pt",config=cfg_path,
                                target_label=target,start_state=(0,1,4) if target else (0,1,2))
                self.assertTrue(result["success"])
                seed = result["boundary_pair"]["target_side"]["state_index"]
                filled = fill(small,seed,target_label=target,boundary=result)
                self.assertEqual(filled["critical_scene_count"],1 if target else 2)
            domain = ScenarioThreeDomain(out/"decision_space_config.json")
            self.assertEqual(domain.state_labels,{(0,1,2):1,(0,1,3):0,(0,1,4):0})
            invalid = [r for r in sim.records(out/"decision_space.csv") if r["is_valid"]=="0"]
            self.assertEqual(len(invalid),3008)
            self.assertTrue(all(not r["label"] and len({r["i1"],r["i2"],r["i3"]})<3 for r in invalid))
            self.assertEqual(len(list(sim.records(out/"missing_states.csv"))),29757)

