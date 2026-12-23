"""Durable V4 gateway counters and response replay."""
import hashlib

import httpx

from api_client import GatewayClient, settings
from common import read_json, write_json, utc_now
from experiments.v4_common import BASE, PROTOCOL, guard_output, obj_hash


class BudgetGateway:
    def __init__(self, directory, *, preflight=False):
        self.directory=guard_output(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.path=self.directory/"api_calls.json"
        self.log=read_json(self.path) if self.path.exists() else {"chat_calls":[], "model_list_calls":[], "http_attempts":[]}
        opts=settings()
        software=PROTOCOL["software"]
        if opts["model"]!=software["gateway_model"] or hashlib.sha256(opts["base_url"].encode()).hexdigest()!=software["gateway_endpoint_sha256"]:
            raise RuntimeError("Gateway model or endpoint differs from the approved protocol")
        lim=PROTOCOL["budget"]["api_stop"]
        self.chat_limit=1 if preflight else lim["max_logical_chat_calls_per_search"]
        self.list_limit=1 if preflight else 0
        self.http_limit=(self.chat_limit+self.list_limit)*(lim["sdk_max_retries_per_call"]+1)
        self.context=None
        transport=httpx.Client(timeout=httpx.Timeout(60.,connect=15.),follow_redirects=False,
                               event_hooks={"request":[self._request],"response":[self._response]})
        self.client=GatewayClient(http_client=transport,max_retries=lim["sdk_max_retries_per_call"])

    def _save(self):
        write_json(self.path,self.log)

    def _request(self, request):
        if len(self.log["http_attempts"])>=self.http_limit:
            raise RuntimeError("V4 HTTP budget exhausted")
        if self.context is None:
            raise RuntimeError("Unaccounted HTTP call")
        kind, number=self.context
        self.log["http_attempts"].append({"kind":kind,"logical_call":number,"started":utc_now(),
                                          "status_code":None})
        request.extensions["v4_request_index"]=len(self.log["http_attempts"])-1
        self._save()

    def _response(self, response):
        idx=response.request.extensions["v4_request_index"]
        self.log["http_attempts"][idx]["status_code"]=response.status_code
        self._save()

    def _invoke(self, kind, prompt, fn, limit):
        items=self.log[kind]
        fingerprint=obj_hash(prompt)
        for entry in items:
            if entry["fingerprint"]==fingerprint and entry["status"]=="completed":
                return entry["output"]
        if len(items)>=limit:
            raise RuntimeError(f"V4 {kind} budget exhausted")
        entry={"fingerprint":fingerprint,"input":prompt,"output":None,
               "status":"in_progress","started":utc_now()}
        items.append(entry)
        self._save()
        self.context=(kind,len(items))
        try:
            output=fn()
        except Exception as exc:
            entry.update(status="failed",error=type(exc).__name__+": "+str(exc).replace(self.client.api_key,"[REDACTED]"))
            raise
        else:
            entry.update(status="completed",output=output)
            return output
        finally:
            self.context=None
            entry["finished"]=utc_now()
            self._save()

    def chat(self, prompt, ordinal):
        ident={"proposal_index":ordinal,"messages":prompt}
        return self._invoke("chat_calls",ident,lambda:self.client.call_model(prompt),self.chat_limit)

    def models(self):
        return self._invoke("model_list_calls",None,self.client.list_models,self.list_limit)

    def counts(self):
        counts={k:len(rows) for k,rows in self.log.items()}
        hist={}
        for row in self.log["http_attempts"]:
            k=(row["kind"],row["logical_call"])
            hist[k]=hist.get(k,0)+1
        return {**counts,"http_retries":sum(max(0,n-1) for n in hist.values()),
                "logical_failures":sum(row["status"]=="failed" for k in ("chat_calls","model_list_calls") for row in self.log[k]),
                "logical_incomplete":sum(row["status"]=="in_progress" for k in ("chat_calls","model_list_calls") for row in self.log[k])}

    def close(self):
        self.client.close()

