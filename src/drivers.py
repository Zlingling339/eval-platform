"""Agent drivers. Command execution is not a sandbox: use trusted local inputs only."""
import json
import math
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from dataclasses import dataclass


@dataclass
class Driver:
    kind: str
    config: dict
    url: str = ''
    headers: dict = None
    body_template: object = None


def build_driver(cfg):
    kind = cfg.get('driver', 'http')
    if kind not in ('command', 'openai_chat'):
        raise ValueError('不支持的驱动')
    try:
        timeout = float(cfg.get('timeout', 30))
        limit = int(cfg.get('max_output_bytes', 1048576))
        if not math.isfinite(timeout) or not 0 < timeout <= 300 or not 1024 <= limit <= 10485760:
            raise ValueError()
    except (TypeError, ValueError, OverflowError):
        raise ValueError('超时或输出限制无效') from None
    c = dict(cfg, timeout=timeout, max_output_bytes=limit)
    if kind == 'command':
        cmd = cfg.get('command')
        if not isinstance(cmd, list) or not cmd or any(not isinstance(x, str) or not x or '\x00' in x for x in cmd):
            raise ValueError('command 必须是非空字符串数组')
        return Driver(kind, c, headers={})
    url = cfg.get('url', '')
    parts = urlsplit(url)
    if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError('openai_chat URL 无效')
    if not isinstance(cfg.get('model'), str) or not cfg['model'].strip():
        raise ValueError('openai_chat 需要 model')
    tools = cfg.get('tools', [])
    _validate_tools(tools)
    headers = {'Authorization': 'Bearer ' + cfg['api_key']} if cfg.get('api_key') else {}
    return Driver(kind, c, url=url, headers=headers)


def _validate_tools(tools):
    if not isinstance(tools, list):
        raise ValueError('tools 必须是数组')
    for t in tools:
        if not isinstance(t, dict) or t.get('type') != 'function' or not isinstance(t.get('function'), dict) or not isinstance(t['function'].get('name'), str) or not t['function']['name'] or not isinstance(t['function'].get('parameters'), dict):
            raise ValueError('tools 必须是 OpenAI function 定义')


def call_driver(driver, case, prompt):
    c = driver.config
    start = time.monotonic()
    if driver.kind == 'openai_chat':
        tools = case.get('tools', c.get('tools', []))
        _validate_tools(tools)
        payload = {'model': c['model'], 'messages': [{'role':'user','content':prompt}]}
        if tools:
            payload['tools'] = tools
        req = urllib.request.Request(driver.url, data=json.dumps(payload, ensure_ascii=False).encode(), headers={'Content-Type':'application/json', **driver.headers}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=c['timeout']) as response:
                raw = response.read(c['max_output_bytes'] + 1)
            if len(raw) > c['max_output_bytes']:
                raise RuntimeError('模型响应超出限制')
            message = json.loads(raw)['choices'][0]['message']
            content = message.get('content') or ''
            if not isinstance(content, str): raise ValueError()
            calls = message.get('tool_calls') or []
            if not isinstance(calls, list): raise ValueError()
            steps = []
            for call in calls:
                f = call['function']
                args = json.loads(f['arguments'])
                if call.get('type') != 'function' or not isinstance(f['name'], str) or not isinstance(args, dict): raise ValueError()
                steps.append({'type':'tool_call_declared', 'name':f['name'], 'args':args, 'id':call.get('id'), 'executed':False})
        except RuntimeError:
            raise
        except Exception:
            raise RuntimeError('模型调用失败或响应格式无效') from None
        return content, int((time.monotonic()-start)*1000), {'execution_status':'not_executed', 'steps':steps}
    data = json.dumps(case.get('input', {}), ensure_ascii=False).encode()
    if len(data) > 1048576: raise RuntimeError('输入超出限制')
    env = {'PATH': os.defpath, 'LANG': 'C.UTF-8'}
    if os.name == 'nt':
        env['SystemRoot'] = os.environ.get('SystemRoot', '')
    try:
        p = subprocess.Popen(c['command'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, env=env, start_new_session=(os.name != 'nt'))
    except Exception:
        raise RuntimeError('命令启动失败') from None
    buffers = [bytearray(), bytearray()]
    exceeded = threading.Event()
    def reader(stream, buf):
        while True:
            chunk = stream.read(8192)
            if not chunk: break
            remaining = c['max_output_bytes'] - len(buf)
            buf.extend(chunk[:max(0, remaining)])
            if len(chunk) > remaining:
                exceeded.set(); break
    def writer():
        try:
            p.stdin.write(data); p.stdin.close()
        except (BrokenPipeError, OSError): pass
    threads = [threading.Thread(target=reader, args=(p.stdout,buffers[0]), daemon=True), threading.Thread(target=reader, args=(p.stderr,buffers[1]), daemon=True), threading.Thread(target=writer, daemon=True)]
    for t in threads: t.start()
    deadline = time.monotonic() + c['timeout']
    while (p.poll() is None or any(t.is_alive() for t in threads)) and not exceeded.is_set() and time.monotonic() < deadline:
        time.sleep(.01)
    timed_out = time.monotonic() >= deadline
    if exceeded.is_set() or timed_out:
        try:
            if os.name != 'nt': os.killpg(p.pid, signal.SIGKILL)
            else: p.kill()
        except (ProcessLookupError, OSError): pass
        p.wait()
        raise RuntimeError('命令输出超出限制' if exceeded.is_set() else '命令超时')
    p.wait()
    if p.returncode != 0: raise RuntimeError('命令退出失败')
    try:
        obj = json.loads(buffers[0].decode('utf-8'))
        if not isinstance(obj, dict) or not isinstance(obj.get('output'), str): raise ValueError()
        trace = obj.get('trace')
    except Exception:
        raise RuntimeError('命令输出必须是包含字符串 output 的 JSON 对象') from None
    return obj['output'], int((time.monotonic()-start)*1000), trace
