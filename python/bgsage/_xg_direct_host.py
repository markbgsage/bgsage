# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""XG plug-in session for :mod:`bgsage.xg_direct`. Windows only, needs pywin32.

Only the child launched here can be stopped here.
"""
import contextlib
import hashlib
import math
import mmap
import os
from pathlib import Path
import secrets
import struct
import subprocess
import threading
import time
import winreg

import win32api
import win32event
import win32job
import winerror

EXE = Path(r"C:\Program Files (x86)\eXtreme Gammon 2\eXtremeGammon2.exe")
DIGEST = '9a6e868be3d34505849cde1a29c0fe96260e455db09f89b2a26ce162b0620f65'
DLL = Path(os.environ.get('BGSAGE_XG_DIRECT_DLL')
           or Path(__file__).resolve().parents[2] / 'build/xg_local.dll').absolute()
KEY = r"Software\GameSite 2000\eXtreme Gammon 2\Dice"
SLOT = 2188
CAPACITY = 32


def _check_idle(exe):
    running = subprocess.check_output(
        ['tasklist.exe', '/FI', 'IMAGENAME eq ' + exe.name, '/FO', 'CSV', '/NH'],
        creationflags=subprocess.CREATE_NO_WINDOW)
    if exe.name.lower().encode() in running.lower():
        raise RuntimeError('Close XG first. The plug-in needs a dedicated instance.')


@contextlib.contextmanager
def _startup_settings():
    """Restore exact previous values even if starting the child fails."""
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY, 0,
                        winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
        original = {}
        for name in ('DLL', 'Method'):
            try:
                original[name] = winreg.QueryValueEx(key, name)
            except FileNotFoundError:
                original[name] = None
        try:
            winreg.SetValueEx(key, 'DLL', 0, winreg.REG_SZ, str(DLL))
            winreg.SetValueEx(key, 'Method', 0, winreg.REG_DWORD, 1)
            yield
        finally:
            for name in ('Method', 'DLL'):
                old = original[name]
                if old is None:
                    with contextlib.suppress(FileNotFoundError):
                        winreg.DeleteValue(key, name)
                else:
                    winreg.SetValueEx(key, name, 0, old[1], old[0])
                    if winreg.QueryValueEx(key, name) != old:
                        raise OSError(f'Could not restore XG Dice\\{name}')


class Host:
    def __init__(self, timeout=180, executable=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self.timeout = timeout
        self.exe = Path(executable or EXE)
        self.lock = threading.RLock()
        self.stack = contextlib.ExitStack()
        self.process = None

    def __enter__(self):
        if self.process is not None:
            raise RuntimeError('Session already used')
        if hashlib.sha256(self.exe.read_bytes()).hexdigest() != DIGEST:
            raise RuntimeError('Unsupported XG build. Direct analysis needs eXtreme Gammon 2.10.199.2658')
        if not DLL.is_file():
            raise FileNotFoundError(f'XG plug-in not found at {DLL}. Build it with scripts/build_xg_direct.ps1 '
                                    'or set BGSAGE_XG_DIRECT_DLL')
        token = secrets.token_hex(16)
        name = 'Local\\XG-' + token
        try:
            # Serialize startup too. Two launchers must never save each other's
            # transient settings as the original XG configuration.
            guard = win32event.CreateMutex(None, False, r'Local\bgsage-xg-head-to-head')
            exists = win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS
            self.stack.callback(guard.Close)
            if exists:
                raise RuntimeError('Another XG analysis session is in use')
            _check_idle(self.exe)
            # Don't orphan a hidden instance if the client unexpectedly exits.
            job = win32job.CreateJobObject(None, name + '-job')
            self.stack.callback(job.Close)
            limit = win32job.JobObjectExtendedLimitInformation
            policy = win32job.QueryInformationJobObject(job, limit)
            policy['BasicLimitInformation']['LimitFlags'] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            win32job.SetInformationJobObject(job, limit, policy)
            self.mem = self.stack.enter_context(mmap.mmap(-1, 8 + CAPACITY*SLOT, name))

            def event(suffix):
                handle = win32event.CreateEvent(None, False, False, name + suffix)
                self.stack.callback(handle.Close)
                return handle

            self.request = event('-request')
            self.done = event('-done')
            info = subprocess.STARTUPINFO()
            info.dwFlags = subprocess.STARTF_USESHOWWINDOW
            info.wShowWindow = subprocess.SW_HIDE
            with _startup_settings():
                self.process = subprocess.Popen(
                    [str(self.exe)], cwd=self.exe.parent, startupinfo=info,
                    env=dict(os.environ, XG_LOCAL_ANALYSIS_SESSION=token))
                win32job.AssignProcessToJobObject(job, int(self.process._handle))
                self._wait(40)
            # XG builds its engine object before it finishes loading the databases.
            time.sleep(2)
            return self
        except BaseException:
            self.close()
            raise

    def _wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if win32event.WaitForSingleObject(self.done, 100) == win32event.WAIT_OBJECT_0:
                status, = struct.unpack_from('<I', self.mem, 4)
                if status:
                    raise RuntimeError(f'XG plug-in error {status:#x}')
                return
            if self.process.poll() is not None:
                raise RuntimeError(f'XG exited ({self.process.returncode})')
        raise TimeoutError('XG did not answer in time')

    def exchange(self, entries):
        if not 1 <= len(entries) <= CAPACITY:
            raise ValueError('Invalid batch size')
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError('Use a live XG session')
            for i, (kind, request) in enumerate(entries):
                start = 8 + i*SLOT
                struct.pack_into('<I2184s', self.mem, start, kind, request)
            struct.pack_into('<II', self.mem, 0, len(entries), 0xffffffff)
            try:
                win32event.SetEvent(self.request)
                self._wait(self.timeout)
                return [self.mem[12+i*SLOT:12+i*SLOT+(2184 if k == 1 else 132)]
                        for i, (k, _) in enumerate(entries)]
            except BaseException:
                self.close()
                raise

    def close(self):
        with self.lock:
            try:
                if self.process is not None and self.process.poll() is None:
                    # End only our private XG instance, without saving the
                    # transient plug-in selection over the original preferences.
                    self.process.terminate()
                    self.process.wait(timeout=10)
            finally:
                self.stack.close()

    def __exit__(self, *exc):
        self.close()
