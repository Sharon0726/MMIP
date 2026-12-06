"""Regression checks for the observed driver query failure; no CUDA is used."""
import tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import patch,Mock
import gpu_guard as g
class EndPoll(Exception):pass
class GuardTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=patch.object(g,"ROOT",Path(self.tmp.name));self.root.start()
 def tearDown(self):self.root.stop();self.tmp.cleanup()
 def test_driver_error_never_launches_job(self):
  with patch.object(g,"query",side_effect=g.TelemetryError("driver failed")),patch.object(g.time,"sleep",side_effect=EndPoll),patch.object(g.subprocess,"Popen") as launch:
   with self.assertRaises(EndPoll):g.acquire(["unused"])
   launch.assert_not_called()
 def test_failed_second_check_never_launches_job(self):
  idle={"index":3,"uuid":"GPU-test-guard","memory_mib":12,"utilization":0,"busy":False}
  with patch.object(g,"query",side_effect=[[idle],g.TelemetryError("lost device")]),patch.object(g.time,"sleep",side_effect=[None,EndPoll]),patch.object(g.subprocess,"Popen") as launch:
   with self.assertRaises(EndPoll):g.acquire(["unused"])
   launch.assert_not_called()
 def test_running_job_yields_when_telemetry_is_lost(self):
  idle={"index":3,"uuid":"GPU-test-guard","memory_mib":12,"utilization":0,"busy":False}
  job=Mock(pid=999999);job.poll.return_value=None;job.wait.return_value=-15
  with patch.object(g,"query",return_value=[idle]),patch.object(g.time,"sleep",side_effect=[None,None,EndPoll]),patch.object(g.subprocess,"Popen",return_value=job),patch.object(g,"process_records",side_effect=g.TelemetryError("lost driver")),patch.object(g,"stop_owned") as stop:
   with self.assertRaises(EndPoll):g.acquire(["unused"])
   stop.assert_called_once_with(job)
 def test_nonzero_smi_is_not_an_empty_idle_list(self):
  error=subprocess.CalledProcessError(255,["nvidia-smi"],output="Unknown Error")
  with patch.object(g.subprocess,"run",side_effect=error):
   with self.assertRaises(g.TelemetryError):g.query()
 def test_unparseable_utilization_is_not_idle(self):
  with patch.object(g,"smi",side_effect=["3, GPU-test, 12, N/A",""]):
   with self.assertRaises(g.TelemetryError):g.query()
if __name__=="__main__":unittest.main()
