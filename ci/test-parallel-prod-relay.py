import unittest,os,sys,importlib.util,io,hashlib,tarfile,json,http.client,urllib.error
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
root=Path(__file__).parent

p=root
sys.path.insert(0,str(p))
os.environ.update(HANDOFF_TOKEN='dummy-no-network',GITHUB_RUN_ID='123456789',GITHUB_RUN_ATTEMPT='1',LEAGUE_WARM_ROUND='3',LEAGUE_PROD_ROUNDS='6',LEAGUE_ACTOR_WIDTH='18')
s=importlib.util.spec_from_file_location('relay',p/'parallel-prod-relay.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def err(code,headers=None): return urllib.error.HTTPError('unprinted',code,'unprinted',headers or {},None)
class R(io.BytesIO):
  status=200
class Test(unittest.TestCase):
  def setUp(self):
    self.addCleanup(patch.stopall)
    patch.object(m.time,'sleep').start()
  def test_download_response_read_reset_and_redirect(self):
    class Cut(R):
      def read(self,*a):raise http.client.IncompleteRead(b'bad')
    signed='https://release-assets.githubusercontent.com/object'
    with patch.object(m,'request',side_effect=[err(302,{'Location':signed}),Cut(),err(302,{'Location':signed}),R(b'ok')]) as transport:
      self.assertEqual(m.read_binary('/releases/assets/1'),b'ok')
      self.assertEqual([c.kwargs.get('auth',True) for c in transport.mock_calls],[True,False,True,False])
  def test_retry_only_get(self):
    with patch.object(m,'request',side_effect=[err(503),R(b'{"ready":true}')]) as transport:
      self.assertEqual(m.obj('GET','/test'),{'ready':True})
      self.assertEqual(transport.call_count,2)
    with patch.object(m,'request',side_effect=TimeoutError) as transport:
      with self.assertRaises(TimeoutError):m.obj('POST','/test',{'ready':True})
      self.assertEqual(transport.call_count,1)
  def test_fail_closed_permanent_and_rate_limit(self):
    with patch.object(m,'request',side_effect=err(401)) as transport:
      with self.assertRaises(urllib.error.HTTPError): m.obj('GET','/test')
      self.assertEqual(transport.call_count,1)
    with patch.object(m,'request',side_effect=[err(429,{'Retry-After':'2'}),R(b'{}')]) as transport:
      self.assertEqual(m.obj('GET','/test'),{})
      self.assertEqual(transport.call_count,2)
      m.time.sleep.assert_called_with(2)
    deadline=m.time.monotonic()+1
    with patch.object(m,'request',side_effect=err(429,{'Retry-After':'4'})) as transport:
      with self.assertRaises(TimeoutError):m.obj('GET','/test',deadline=deadline)
      self.assertEqual(transport.call_count,1)
  def test_attempts_and_deadline_are_bounded(self):
    with patch.object(m,'request',side_effect=TimeoutError) as transport:
      with self.assertRaises(TimeoutError):m.read_binary('/test')
      self.assertEqual(transport.call_count,3)
      with self.assertRaises(TimeoutError):m.read_binary('/test',deadline=m.time.monotonic()-1)
      self.assertEqual(transport.call_count,3)
  def test_receive_validates_digest_and_completes_exact_packets(self):
    wave='s0-w0.tar';payload=io.BytesIO()
    with tarfile.open(fileobj=payload,mode='w') as t:
      for n,b in [('item.zst',b'compressed'),('item.json',b'{}')]:
        i=tarfile.TarInfo(n);i.size=len(b);t.addfile(i,io.BytesIO(b))
    body=payload.getvalue()
    for correct in [True,False]:
      with self.subTest(correct=correct), TemporaryDirectory() as d:
        folder=Path(d)
        asset={'id':2,'name':wave,'state':'uploaded','size':len(body),'digest':'sha256:'+(hashlib.sha256(body).hexdigest() if correct else '0'*64)}
        with patch.object(m,'ready_draft',return_value={'id':1}),patch.object(m,'groups',return_value={wave:['item']}):
          with patch.object(m,'request',side_effect=[R(json.dumps([asset]).encode()),TimeoutError(),R(body)]) as transport:
            if correct:
              m.receive(folder,None)
              self.assertEqual({p.name for p in (folder/'packets').iterdir()},{'item.zst','item.json'})
              self.assertEqual(json.loads((folder/'work-result.json').read_text())['waves'],1)
            else:
              with self.assertRaises(AssertionError):m.receive(folder,None)
              self.assertFalse((folder/'work-result.json').exists())
              self.assertEqual(list((folder/'packets').iterdir()),[])
            self.assertEqual(transport.call_count,3)
  def test_receive_retries_listed_wave_404_within_existing_budget(self):
      wave='s0-w0.tar'; buf=io.BytesIO()
      with tarfile.open(fileobj=buf,mode='w') as tar:
          for name,data in [('item.zst',b'compressed'),('item.json',b'{}')]:
              member=tarfile.TarInfo(name); member.size=len(data)
              tar.addfile(member,io.BytesIO(data))
      body=buf.getvalue()
      asset={'id':2,'name':wave,'state':'uploaded','size':len(body),
             'digest':'sha256:'+hashlib.sha256(body).hexdigest()}
      url='https://release-assets.githubusercontent.com/object'
      cases={
          'api_lag':([err(404),R(body)],True),
          'cdn_lag':([err(302,{'Location':url}),err(404),
                      err(302,{'Location':url}),R(body)],True),
          'permanent':([err(404),err(404),err(404)],False),
      }
      for name,(reads,complete) in cases.items():
          with self.subTest(case=name), TemporaryDirectory() as location:
              dst=Path(location)
              with patch.object(m,'ready_draft',return_value={'id':1}),patch.object(m,'groups',return_value={wave:['item']}):
                  with patch.object(m,'request',side_effect=[R(json.dumps([asset]).encode()),*reads]) as transport:
                      if complete:
                          m.receive(dst,None)
                          self.assertEqual((dst/'packets'/'item.zst').read_bytes(),b'compressed')
                          self.assertEqual(json.loads((dst/'work-result.json').read_text())['waves'],1)
                      else:
                          with self.assertRaises(urllib.error.HTTPError) as failure:
                              m.receive(dst,None)
                          self.assertEqual(failure.exception.code,404)
                          self.assertFalse((dst/'work-result.json').exists())
                          self.assertEqual(list((dst/'packets').iterdir()),[])
                      self.assertEqual(transport.call_count,len(reads)+1)
                      self.assertTrue(all(c.args[0]=='GET' for c in transport.mock_calls))
                      self.assertTrue(all(c.kwargs.get('auth') is False
                                          for c in transport.mock_calls if c.args[1]==url))
if __name__=='__main__':unittest.main(verbosity=2)
