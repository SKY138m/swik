#include <mutex>
#include <thread>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
namespace emu{thread_local Fiber*cur;thread_local dim3 g_block,g_grid,g_dim;thread_local std::vector<Fiber>fb;thread_local void*main_sp;static thread_local std::function<void()>*fn;
static const size_t SS=65536;
extern "C" void emu_entry(){(*fn)();cur->st=DONE;emu_switch(&cur->sp,main_sp);abort();}
asm(".text\n.globl emu_switch\nemu_switch:\n push %rbp\n push %rbx\n push %r12\n push %r13\n push %r14\n push %r15\n mov %rsp,(%rdi)\n mov %rsi,%rsp\n pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbx\n pop %rbp\n ret\n");
std::mutex mu; long launches,groups;
// What the host asked for since the start; index order is that of emu_counts().
enum{LAUNCH,ORDERED,COPY,SMALL_COPY,EVENT,STREAM_WAIT,HOST_WAIT,COUNTS}; static long counts[COUNTS];
thread_local bool beside_aware; static thread_local bool beside_next; static thread_local long ordered;
// Launches that may run at the same time: an ordinary launch and the ones that
// were started beside it.  They run later, last one first, so a launch that
// needs an earlier one of its set changes the results.
struct Queued{dim3 grid,block;std::function<void()>f;};
static std::recursive_mutex qmu; static std::vector<Queued> queued;
static void run_now(dim3 grid,dim3 block,std::function<void()>*f);
void flush(){std::lock_guard<std::recursive_mutex> lk(qmu);std::vector<Queued> q;q.swap(queued);for(size_t i=q.size();i-->0;)run_now(q[i].grid,q[i].block,&q[i].f);}
// A captured graph is the list of launches and copies made between begin and end.
typedef std::vector<std::function<void()>> Graph;
static thread_local Graph*capture;
void run(dim3 grid,dim3 block,std::function<void()>*f){
 const bool aware=beside_aware,beside=beside_next;beside_aware=beside_next=false;
 if(beside&&!aware){fprintf(stderr,"emu: my_hip_beside_next before a launch that ignores it\n");abort();}
 if(capture){capture->push_back([grid,block,k=*f]()mutable{run(grid,block,&k);});return;}
 std::lock_guard<std::recursive_mutex> lk(qmu);counts[LAUNCH]++;
 if(!beside){counts[ORDERED]++;ordered++;flush();}
 queued.push_back(Queued{grid,block,*f});}
static void run_body(dim3 grid,dim3 block,std::function<void()>*f);
static void run_now(dim3 grid,dim3 block,std::function<void()>*f){
 std::lock_guard<std::mutex> lk(mu);launches++;groups+=grid.x*grid.y;run_body(grid,block,f);}
// A launch of a second stream: every workgroup has a host thread, so that the
// groups can wait for each other and for the launches of the main stream.
static std::vector<std::thread>&apart=*new std::vector<std::thread>;static void*apart_stream;static thread_local int only=-1;
static thread_local std::vector<char*>st;
static void join_apart(){for(auto&t:apart)t.join();apart.clear();}
void run_apart(dim3 grid,dim3 block,void*s,std::function<void()>f){join_apart();apart_stream=s;counts[LAUNCH]++;
 for(unsigned x=0;x<grid.x;x++)apart.emplace_back([=]()mutable{only=x;run_body(grid,block,&f);for(char*p:st)munmap(p,SS);});}
static void run_body(dim3 grid,dim3 block,std::function<void()>*f){fn=f;size_t n=block.x;g_grid=grid;g_dim=block;
 while(st.size()<n)st.push_back((char*)mmap(0,SS,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
 fb.assign(n,Fiber{});
 for(unsigned y=grid.y;y-->0;)for(unsigned x=grid.x;x-->0;){if(only>=0&&(int)x!=only)continue;g_block=dim3(x,y,0);
  for(size_t i=0;i<n;i++){Fiber&q=fb[i];q.stk=st[i];void**s=(void**)(st[i]+SS-64);*--s=0;*--s=(void*)emu_entry;for(int r=0;r<6;r++)*--s=0;q.sp=s;q.st=RUN;q.t=dim3(i,0,0);q.seq=0;}
  for(;;){bool any=false,alld=true;
   for(size_t w=0;w<n;w+=32){for(;;){bool wv=false;size_t e=std::min(n,w+32);for(size_t i=w;i<e;i++){Fiber&q=fb[i];if(q.st==RUN||q.st==WAVE){q.st=RUN;cur=&q;emu_switch(&main_sp,q.sp);}}
     for(size_t i=w;i<e;i++)if(fb[i].st==WAVE)wv=true;if(!wv)break;}}
   for(auto&q:fb){if(q.st!=DONE)alld=false;if(q.st==BAR){any=true;}}
   if(alld)break;if(!any)abort();for(auto&q:fb)if(q.st==BAR)q.st=RUN;}
 }}
}
static int copy(void*d,const void*s,size_t b){if(b&&!emu::capture){emu::counts[emu::COPY]++;if(b<=16384)emu::counts[emu::SMALL_COPY]++;}emu::flush();if(emu::capture){emu::capture->push_back([=]{memmove(d,s,b);});return 0;}memmove(d,s,b);return 0;}
extern "C" {
long emu_launches(){return emu::counts[emu::LAUNCH];}
void emu_counts(long*out){for(int i=0;i<emu::COUNTS;i++)out[i]=emu::counts[i];}
void my_hip_beside_next(void*){emu::beside_next=true;}
int32_t my_hip_take_beside(void*){return 0;}
void my_hip_beside_cancel(){emu::beside_next=false;}
uint64_t my_hip_ordered_launches(void*){return emu::ordered;}
int32_t my_hip_stream_query(void*){emu::flush();return 0;}
const char* my_hip_error_string(int32_t e){return "emu error";}
int32_t my_hip_device_count(int32_t*c){*c=1;return 0;}
int32_t my_hip_set_device(int32_t){return 0;}
int32_t my_hip_mem_free(size_t*b){*b=(size_t)16<<30;return 0;}
int32_t my_hip_wmma_gfx12_supported(){return 1;}
int32_t my_hip_pci_bus_id(int32_t,char*b,int32_t l){snprintf(b,l,"0000:00:00.0");return 0;}
int32_t my_hip_device_info(int32_t,char*n,size_t nl,char*a,size_t al,size_t*m,int32_t*ws){snprintf(n,nl,"emu");snprintf(a,al,"gfx1201");*m=(size_t)16<<30;*ws=32;return 0;}
int32_t my_hip_device_cu_count(int32_t,int32_t*c){*c=64;return 0;}
int32_t my_hip_versions(int32_t*a,int32_t*b){*a=*b=0;return 0;}
int32_t my_hip_event_synchronize(void*){emu::counts[emu::HOST_WAIT]++;emu::flush();return 0;}
int32_t my_hip_event_query(void*){emu::flush();return 0;}
int32_t my_hip_malloc(void**p,size_t b){*p=aligned_alloc(256,(b+511)&~(size_t)255);memset(*p,0xAB,(b+511)&~(size_t)255);return 0;}
int32_t my_hip_free(void*p){emu::flush();free(p);return 0;}
int32_t my_hip_memcpy_h2d(void*d,const void*s,size_t b,void*){return copy(d,s,b);}
int32_t my_hip_memcpy_d2h(void*d,const void*s,size_t b,void*){return copy(d,s,b);}
int32_t my_hip_memcpy_d2d(void*d,const void*s,size_t b,void*){return copy(d,s,b);}
int32_t my_hip_stream_create(void**s){*s=malloc(8);return 0;}
int32_t my_hip_stream_create_apart(void**s){*s=malloc(8);return 0;}
int32_t my_hip_stream_destroy(void*s){free(s);return 0;}
int32_t my_hip_stream_sync(void*s){emu::counts[emu::HOST_WAIT]++;emu::flush();if(s==emu::apart_stream)emu::join_apart();return 0;}
int32_t my_hip_event_create(void**e){*e=malloc(8);return 0;}
int32_t my_hip_event_destroy(void*e){free(e);return 0;}
int32_t my_hip_event_record(void*,void*){emu::counts[emu::EVENT]++;return 0;}
int32_t my_hip_stream_wait_event(void*,void*){emu::counts[emu::STREAM_WAIT]++;return 0;}
int32_t my_hip_event_elapsed_ms(float*m,void*,void*){*m=0;return 0;}
int32_t my_hip_stream_begin_capture(void*){emu::flush();emu::capture=new emu::Graph;return 0;}
int32_t my_hip_stream_end_capture_instantiate(void*,void**g){*g=emu::capture;emu::capture=nullptr;return 0;}
int32_t my_hip_graph_launch(void*g,void*){for(auto&f:*(emu::Graph*)g)f();return 0;}
int32_t my_hip_graph_exec_destroy(void*g){delete (emu::Graph*)g;return 0;}
}
// Plain versions of the matmul.hip functions that Nano calls.
#ifndef EMU_MATMUL
extern "C" int32_t my_hip_matmul_f32(const float*x,const float*w,float*y,int32_t m,int32_t n,int32_t k,void*){emu::flush();
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){float s=0;for(int c=0;c<k;c++)s+=x[(long)i*k+c]*w[(long)j*k+c];y[(long)i*n+j]=s;}return 0;}
extern "C" int32_t my_hip_matmul_wmma(const float*x,const uint16_t*w,float*y,int32_t m,int32_t n,int32_t k,void*){emu::flush();
 const _Float16*f=(const _Float16*)w;for(int i=0;i<m;i++)for(int j=0;j<n;j++){float s=0;for(int c=0;c<k;c++)s+=(float)(_Float16)x[(long)i*k+c]*(float)f[(long)j*k+c];y[(long)i*n+j]=s;}return 0;}
extern "C" int32_t my_hip_f32_to_f16(const float*x,uint16_t*y,int64_t n,void*){emu::flush();for(int64_t i=0;i<n;i++)((_Float16*)y)[i]=(_Float16)x[i];return 0;}
extern "C" int32_t my_hip_matmul_wmma_f16_f32(const uint16_t*x,const uint16_t*w,float*y,int32_t m,int32_t n,int32_t k,void*){emu::flush();
 const _Float16*g=(const _Float16*)x,*f=(const _Float16*)w;for(int i=0;i<m;i++)for(int j=0;j<n;j++){float s=0;for(int c=0;c<k;c++)s+=(float)g[(long)i*k+c]*(float)f[(long)j*k+c];y[(long)i*n+j]=s;}return 0;}
extern "C" int32_t my_hip_matmul_wmma_i8_blk256_f32(const int8_t*x,const float*sx,const int8_t*w,const float*sw,float*y,int32_t m,int32_t n,int32_t k,void*){emu::flush();
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){float s=0;for(int b=0;b<k/256;b++){int a=0;const int8_t*p=x+(long)i*k+b*256,*q=w+(long)j*k+b*256;for(int c=0;c<256;c++)a+=p[c]*q[c];s+=(float)a*(sx[(long)i*(k/256)+b]*sw[(long)j*(k/256)+b]);}y[(long)i*n+j]=s;}return 0;}
#endif
