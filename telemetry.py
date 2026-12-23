"""Per-process WDDM counters, timed only while the training loop is live."""
import ctypes as ct
import os
import sys
import threading
import time
import numpy as np


class Numeric(ct.Structure):
    _fields_ = [("status",ct.c_uint32),("value",ct.c_double)]


class Sample(ct.Structure):
    _fields_ = [("name",ct.c_wchar_p),("measurement",Numeric)]


class Pdh:
    def __init__(self):
        self.pdh=ct.WinDLL("pdh.dll")
        self.handle=ct.c_void_p()
        self.counters=[]
        self.validate(self.pdh.PdhOpenQueryW(None,0,ct.byref(self.handle)))
        for path in (r"\GPU Engine(*)\Utilization Percentage",r"\GPU Process Memory(*)\Dedicated Usage"):
            counter=ct.c_void_p()
            self.validate(self.pdh.PdhAddEnglishCounterW(self.handle,path,0,ct.byref(counter)))
            self.counters.append(counter)
        self.prefix=f"pid_{os.getpid()}_"
        self.validate(self.pdh.PdhCollectQueryData(self.handle))

    @staticmethod
    def validate(result):
        if result:raise OSError(f"WDDM PDH code 0x{result&0xffffffff:08x}")

    def read(self,counter):
        size,number=ct.c_uint32(),ct.c_uint32()
        args=(counter,0x8000|0x200,ct.byref(size),ct.byref(number))
        result=self.pdh.PdhGetFormattedCounterArrayW(*args,None)
        if (result&0xffffffff)!=0x800007d2:
            self.validate(result)
        if not size.value:return {}
        buf=ct.create_string_buffer(size.value+65536)
        size.value=len(buf)
        self.validate(self.pdh.PdhGetFormattedCounterArrayW(*args,buf))
        records=ct.cast(buf,ct.POINTER(Sample))
        return {records[idx].name:float(records[idx].measurement.value)
                for idx in range(number.value)
                if records[idx].name.startswith(self.prefix) and records[idx].measurement.status in (0,1)}

    def once(self):
        self.validate(self.pdh.PdhCollectQueryData(self.handle))
        engines,memory=map(self.read,self.counters)
        name=max(engines,key=engines.get) if engines else ""
        return engines.get(name,0.),name.partition("engtype_")[2],sum(memory.values())/1048576

    def close(self):
        self.pdh.PdhCloseQuery(self.handle)


class Monitor:
    def __init__(self,enabled,interval=.4):
        self.enabled=enabled and sys.platform=="win32"
        self.stop=threading.Event()
        self.rows=[]
        self.errors=[]
        self.interval=interval

    def start(self):
        if self.enabled:
            try:
                self.query=Pdh()
                self.thread=threading.Thread(target=self.loop,daemon=True)
                self.origin=time.perf_counter()
                self.thread.start()
            except OSError as err:
                self.errors.append(str(err))
                self.enabled=False

    def loop(self):
        while not self.stop.wait(self.interval):
            try:
                utilization,name,mib=self.query.once()
                self.rows.append([round(time.perf_counter()-self.origin,4),round(utilization,3),name,round(mib,2)])
            except OSError as err:
                self.errors.append(str(err))

    def finish(self):
        if self.enabled:
            self.stop.set()
            self.thread.join()
            self.query.close()
        out=dict(errors=self.errors,samples=self.rows,interval_seconds=self.interval,
                 pid=os.getpid(),kind="process_busiest_engine")
        if self.rows:
            values=np.asarray([row[1] for row in self.rows])
            out.update(mean_pct=round(float(values.mean()),2),
                       p50_pct=round(float(np.median(values)),2),
                       p90_pct=round(float(np.quantile(values,.9)),2),
                       peak_mib=max(row[-1] for row in self.rows))
        return out
