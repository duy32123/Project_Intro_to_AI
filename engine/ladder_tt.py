"""History-aware transposition bounds for the optional strength-search rung."""
from ladder_uci import MatchSearch
from ladder_fast import FastBoard
from search import MATE
class HistoryBoard(FastBoard):
    """Counts since last capture/forward pawn move suffice for future repetition."""
    def __init__(self,*args):
        super().__init__(*args)
        self.context={self.key:1}
        self.old_context=[]
    def push(self,m):
        old=self.context
        pawn=abs(self.a[m[0]])==1 and m[0]//9!=m[1]//9
        q=super().push(m)
        if pawn or q:
            self.old_context.append(old);self.context={self.key:1}
        else:
            self.old_context.append(None)
            old[self.key]=old.get(self.key,0)+1
        return q
    def pop(self,m,q):
        old=self.old_context.pop()
        if old is None:
            self.context[self.key]-=1
            if self.context[self.key]==0: del self.context[self.key]
        else: self.context=old
        super().pop(m,q)

class BoundSearch(MatchSearch):
    """Cache complete search results. Use only compatible bounds/remaining depth."""
    def __init__(self,*args):
        super().__init__(*args); self.bounds={}
    def visit(self,b,d,alpha,beta,ply):
        if d<1 or not ply or self.stop_event.is_set():
            return super().visit(b,d,alpha,beta,ply)
        key=(b.key,d,b.ply,ply,frozenset(b.context.items()))
        cached=self.bounds.get(key)
        if cached:
            value,bound,move=cached
            if bound=='exact' or (bound=='lower' and value>=beta) or (bound=='upper' and value<=alpha):
                self.nodes+=1
                return value,move
        value,move=super().visit(b,d,alpha,beta,ply)
        bound='upper' if value<=alpha else 'lower' if value>=beta else 'exact'
        if len(self.bounds)<65536: self.bounds[key]=(value,bound,move)
        return value,move
