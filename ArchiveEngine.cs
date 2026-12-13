using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.Runtime.InteropServices;

// Mirrors archive/6800ce7c/recsys/{index,retrieval}.hpp, one group per worker.
public static class ArchiveEngine {
    const int D=86400, Inf=100*D;
    struct Event { public int group,user,id,age,kind; }
    struct Item { public int group,id,loc; }
    struct Query { public int group,user,id; }
    struct Visit { public int id,age,views,fav,msg,old,today; }
    struct Peer { public int pos,lo,hi; }
    class Stats {
        public int loc,views,fav,msg,users,h6,h24,h72,f24,m24,m72,last=Inf,first,lastmsg=Inf;
        public float pop;
        public List<Peer> peers;
        public void Add(Visit v,int j,int lo,int hi){
            users++;views+=v.views;
            if(v.fav<Inf)fav++;if(v.msg<Inf)msg++;
            if(v.age<=D/4)h6++;if(v.age<=D)h24++;if(v.age<=3*D)h72++;
            if(v.fav<=D)f24++;if(v.msg<=D)m24++;if(v.msg<=3*D)m72++;
            last=Math.Min(last,v.age);first=Math.Max(first,v.old);lastmsg=Math.Min(lastmsg,v.msg);
            if(hi-lo>1)(peers??=new List<Peer>()).Add(new Peer{pos=j,lo=lo,hi=hi});
        }
    }
    class Row {
        public int own=-1,common,close,after,contacts,favorites,recent,sources,lastSource=-1;
        public float pair,affinity,toContact,best,score;
        public int id;
    }
    static T[] Read<T>(string name,int start,int count) where T:struct {
        var a=new T[count];
        using var s=File.OpenRead(name+".bin");
        s.Position=(long)start*Marshal.SizeOf<T>();
        s.ReadExactly(MemoryMarshal.AsBytes(a.AsSpan()));
        return a;
    }
    static void Group(int[] z,string root) {
        int g=z[0];
        var h=Read<Event>(root+"h"+z[1],z[2],z[3]);
        var catalog=Read<Item>(root+"cat",z[4],z[5]);
        var qs=Read<Query>(root+"q",z[6],z[7]);
        var stats=new Dictionary<int,Stats>(catalog.Length);
        foreach(var it in catalog)stats.Add(it.id,new Stats{loc=it.loc});
        var profiles=new Dictionary<int,(int,int)>();
        var vs=new Visit[h.Length];
        int used=0;
        var positions=new Dictionary<int,int>();
        // Input order is signed user id. Rotate to uint order to reproduce peer tie breaks.
        int split=Array.FindIndex(h,e=>e.user>=0);
        if(split<0)split=h.Length;
        foreach(var (from,to) in new[]{(split,h.Length),(0,split)}){
            for(int j=from;j<to;){
                int lo=used,u=h[j].user;
                positions.Clear();
                while(j<to && h[j].user==u){
                    var e=h[j++];
                    if(!positions.TryGetValue(e.id,out int k)){
                        positions[e.id]=k=used++;
                        vs[k]=new Visit{id=e.id,age=e.age,fav=Inf,msg=Inf};
                    }
                    ref var v=ref vs[k];
                    v.old=e.age;
                    if(e.age<=D)v.today++;
                    if(e.kind==0)v.views++;
                    if(e.kind==1)v.fav=Math.Min(v.fav,e.age);
                    if(e.kind==2)v.msg=Math.Min(v.msg,e.age);
                }
                profiles[u]=(lo,used);
                for(int k=lo;k<used;k++)stats[vs[k].id].Add(vs[k],k,lo,used);
            }
        }
        foreach(var s in stats.Values){
            float traffic=s.h6+.65f*s.h24+.18f*s.h72+.025f*s.users;
            float demand=4*s.m24+s.m72+.25f*s.msg+.6f*s.f24+.08f*s.fav;
            s.pop=(traffic+2.5f*demand)/MathF.Pow(10f+s.users,.36f);
            if(s.peers!=null && s.peers.Count>700)
                s.peers=s.peers.OrderBy(p=>vs[p.pos].age).ThenBy(p=>p.pos).Take(700).ToList();
        }
        var top=stats.Keys.OrderByDescending(i=>stats[i].pop).ThenBy(i=>i).ToArray();
        var local=top.GroupBy(i=>stats[i].loc).ToDictionary(x=>x.Key,x=>x.ToArray());
        using var file=new BufferedStream(File.Create(root+"rows/"+g+".bin"),262144);
        var buffer=new float[59];
        var rows=new Dictionary<int,Row>();

        foreach(var q in qs){
            var (lo,hi)=profiles.GetValueOrDefault(q.user);
            int n=hi-lo,primary=-1,age=Inf,fav=0,msg=0,today=0;
            var a=stats[q.id];
            var locs=new Dictionary<int,int>();
            rows.Clear();
            Row Get(int id){
                if(!rows.TryGetValue(id,out var c))rows[id]=c=new Row{id=id};
                return c;
            }
            for(int p=lo;p<hi;p++){
                var v=vs[p];
                if(v.id==q.id){primary=p;age=v.age;}
                int l=stats[v.id].loc;
                locs[l]=locs.GetValueOrDefault(l)+1;
                if(v.fav<Inf)fav++;if(v.msg<Inf)msg++;if(v.age<=D)today++;
                Get(v.id).own=p;
            }
            void Expand(int pos,float importance){
                int source=vs[pos].id;
                var peers=stats[source].peers;
                if(peers==null)return;
                float norm=importance/MathF.Sqrt(5+peers.Count);
                foreach(var peer in peers){
                    if(peer.lo==lo)continue;
                    float scale=norm/MathF.Sqrt(2+peer.hi-peer.lo);
                    for(int j=Math.Max(peer.lo,peer.pos-18);j<Math.Min(peer.hi,peer.pos+19);j++){
                        var v=vs[j];
                        if(j==peer.pos || v.id==q.id)continue;
                        int dt=Math.Abs(vs[peer.pos].age-v.age);
                        float near=1f/(1f+dt/7200f+.22f*Math.Abs(j-peer.pos));
                        float wt=scale*(.15f+near)/(1f+v.age/(14f*D));
                        var c=Get(v.id);
                        bool f=v.fav<Inf,m=v.msg<Inf;
                        if(source==q.id){
                            c.common++;if(dt<=1800)c.close++;if(v.age<vs[peer.pos].age)c.after++;
                            if(v.age<=3*D)c.recent++;if(m)c.contacts++;if(f)c.favorites++;c.pair+=wt;
                        }
                        c.affinity+=wt*(1f+(f?.55f:0)+(m?1.3f:0));
                        if(m)c.toContact+=wt;
                        c.best=Math.Max(c.best,wt);
                        if(pos!=c.lastSource){c.sources++;c.lastSource=pos;}
                    }
                }
            }
            if(primary>=0)Expand(primary,1);
            int extra=0;
            for(int p=lo;p<hi && extra<6;p++){
                if(p==primary)continue;
                var v=vs[p];
                bool strong=v.fav<Inf || v.msg<Inf;
                if(extra>=4 && !strong)continue;
                Expand(p,(strong?1.15f:.8f)/(1f+v.age/(5f*D)+.17f*extra));
                extra++;
            }
            foreach(int id in local[a.loc].Take(100))Get(id);
            foreach(int id in top.Take(180))Get(id);
            if(msg+101>180 && top.Length>180){
                int remain=100;
                foreach(var it in catalog){
                    if(it.id==q.id)continue;
                    var c=Get(it.id);
                    if((c.own<0 || vs[c.own].msg==Inf) && --remain==0)break;
                }
            }
            var valid=new List<Row>(rows.Count);
            foreach(var c in rows.Values){
                if(c.id==q.id || (c.own>=0 && vs[c.own].msg<Inf))continue;
                var s=stats[c.id];
                float personal=0;
                if(c.own>=0){
                    var v=vs[c.own];
                    personal=(3f+(v.fav<Inf?4f:0)+.4f*Math.Min(v.views,5))/(1f+v.age/(7f*D));
                }
                float related=(c.affinity+c.toContact+.45f*c.pair)/MathF.Pow(6+s.users,.29f);
                c.score=(s.loc==a.loc?1.4f:1f)*(personal+45f*related+.13f*(float)Math.Log(1d+s.pop));
                valid.Add(c);
            }
            foreach(var c in valid.OrderByDescending(x=>x.score).ThenBy(x=>x.id).Take(100)){
                var s=stats[c.id];int loc=locs.GetValueOrDefault(s.loc);
                bool seen=c.own>=0;
                var v=seen?vs[c.own]:new Visit{age=Inf,fav=Inf,msg=Inf};
                int k=0;
                void F(double x)=>buffer[k++]=(float)x;
                void Id(int x)=>buffer[k++]=BitConverter.Int32BitsToSingle(x);
                Id(q.user);Id(q.id);Id(c.id);
                F(c.score);F(a.loc==s.loc?1:0);F(loc);F(loc/(double)Math.Max(1,n));
                F(local[s.loc].Length);F(top.Length);F(age);F(a.users);F(a.msg);F(n);F(fav);F(msg);F(today);
                F(seen?1:0);F(v.views);F(v.fav<Inf?1:0);F(v.age);F(v.fav);F(seen?v.old-v.age:0);
                F(v.today);F(seen?c.own-lo:-1);F(seen?Math.Abs(v.age-age):-1);
                F(s.users);F(s.views);F(s.fav);F(s.msg);F(s.h6);F(s.h24);F(s.h72);F(s.f24);F(s.m24);F(s.m72);
                F(s.last);F(s.first);F(s.lastmsg);F((s.msg+.4)/(s.users+16d));F((s.fav+1d)/(s.users+12d));
                F((s.m72+.3)/(s.h72+10d));F((s.h24+1d)/(s.h72+4d));F(s.views/(s.users+1d));F(s.pop);
                F(c.common);F(c.close);F(c.after);F(c.contacts);F(c.favorites);F(c.recent);F(c.pair);
                F(c.common/Math.Sqrt((s.users+2d)*(a.users+2d)));F((c.contacts+.2)/(c.common+5d));F(c.common/(s.users+2d));
                F(c.affinity);F(c.toContact);F(c.best);F(c.sources);F(c.affinity/Math.Sqrt(s.users+4d));
                if(k!=59)throw new Exception("width");
                file.Write(MemoryMarshal.AsBytes(buffer.AsSpan()));
            }
        }
    }
    public static void Run(int day,int jobs){
        string root=$"cache/orig{day}/";
        Directory.CreateDirectory(root+"rows");
        var groups=File.ReadLines(root+"index.txt").Select(l=>l.Split(' ').Select(int.Parse).ToArray()).OrderByDescending(z=>z[7]).ToArray();
        int done=0;
        Parallel.ForEach(groups,new ParallelOptions{MaxDegreeOfParallelism=jobs},z=>{
            Group(z,root);
            if(System.Threading.Interlocked.Increment(ref done)%500==0)Console.WriteLine($"{day}: {done} groups");
        });
        Console.WriteLine($"{day} done");
    }
}
