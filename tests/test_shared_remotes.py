import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from agymolden.calc_runner.remote_ssh import RemoteHostConfig, get_all_remote_hosts
from agymolden.calc_runner.shared_remotes import (
    delete_shared_remote,
    load_shared_remote_hosts,
    upsert_shared_remote,
)


class TestSharedRemotes(unittest.TestCase):
    def test_upsert_load_delete_and_preserve_extra_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            remotes_file = Path(tmp) / "remotes.json"
            remotes_file.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "remotes": [
                            {
                                "name": "HPC",
                                "protocol": "sshfs",
                                "host": "hpc.edu",
                                "user": "chem",
                                "port": 2222,
                                "remote_path": "/scratch",
                                "vpn_name": "CampusVPN",
                            }
                        ],
                        "vpns": [],
                    }
                ),
                encoding="utf-8",
            )
            cfg = RemoteHostConfig(
                alias="HPC",
                hostname="hpc.edu",
                user="chem",
                port=2222,
                remote_workdir="/scratch/jobs",
                use_slurm=True,
                password="never-persist-this",
            )
            upsert_shared_remote(cfg, path=remotes_file)
            raw = json.loads(remotes_file.read_text(encoding="utf-8"))
            self.assertNotIn("password", raw["remotes"][0])
            self.assertEqual(raw["remotes"][0]["vpn_name"], "CampusVPN")
            self.assertTrue(raw["remotes"][0]["use_slurm"])
            if os.name != "nt":
                mode = stat.S_IMODE(remotes_file.stat().st_mode)
                self.assertEqual(mode, 0o600)

            loaded = load_shared_remote_hosts(path=remotes_file)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].remote_workdir, "/scratch/jobs")
            self.assertTrue(loaded[0].use_slurm)

            old_env = os.environ.get("AGYAPPS_REMOTES_PATH")
            os.environ["AGYAPPS_REMOTES_PATH"] = str(remotes_file)
            try:
                all_hosts = get_all_remote_hosts()
                self.assertTrue(any(h.alias == "HPC" for h in all_hosts))
            finally:
                if old_env is None:
                    os.environ.pop("AGYAPPS_REMOTES_PATH", None)
                else:
                    os.environ["AGYAPPS_REMOTES_PATH"] = old_env

            self.assertTrue(delete_shared_remote("HPC", path=remotes_file))
            self.assertEqual(load_shared_remote_hosts(path=remotes_file), [])


if __name__ == "__main__":
    unittest.main()
