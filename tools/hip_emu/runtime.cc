#include <mutex>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
namespace emu{Fiber*cur;dim3 g_block,g_grid,g_dim;std::vector<Fiber>fb;void*main_sp;static std::function<void()>*fn;
static const size_t SS=65536;
extern "C" void emu_entry(){(*fn)();cur->st=DONE;emu_switch(&cur->sp,main_sp);abort();}
asm(".text\n.globl emu_switch\nemu_switch:\n push %rbp\n push %rbx\n push %r12\n push %r13\n push %r14\n push %r15\n mov %rsp,(%rdi)\n mov %rsi,%rsp\n pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbx\n pop %rbp\n ret\n");
std::mutex mu; long launches,groups;
// A captured graph is the list of launches and copies made between begin and end.
typedef std::vector<std::function<void()>> Graph;
static thread_local Graph*capture;
void run(dim3 grid,dim3 block,std::function<void()>*f){
 if(capture){capture->push_back([grid,block,k=*f]()mutable{run(grid,block,&k);});return;}
 std::lock_guard<std::mutex> lk(mu);launches++;groups+=grid.x*grid.y;fn=f;size_t n=block.x;g_grid=grid;g_dim=block;static std::vector<char*>st;
 while(st.size()<n)st.push_back((char*)mmap(0,SS,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
 fb.assign(n,Fiber{});
 for(unsigned y=0;y<grid.y;y++)for(unsigned x=0;x<grid.x;x++){g_block=dim3(x,y,0);
  for(size_t i=0;i<n;i++){Fiber&q=fb[i];q.stk=st[i];void**s=(void**)(st[i]+SS-64);*--s=0;*--s=(void*)emu_entry;for(int r=0;r<6;r++)*--s=0;q.sp=s;q.st=RUN;q.t=dim3(i,0,0);q.seq=0;}
  for(;;){bool any=false,alld=true;
   for(size_t w=0;w<n;w+=32){for(;;){bool wv=false;size_t e=std::min(n,w+32);for(size_t i=w;i<e;i++){Fiber&q=fb[i];if(q.st==RUN||q.st==WAVE){q.st=RUN;cur=&q;emu_switch(&main_sp,q.sp);}}
     for(size_t i=w;i<e;i++)if(fb[i].st==WAVE)wv=true;if(!wv)break;}}
   for(auto&q:fb){if(q.st!=DONE)alld=false;if(q.st==BAR){any=true;}}
   if(alld)break;if(!any)abort();for(auto&q:fb)if(q.st==BAR)q.st=RUN;}
 }}
}
static int copy(void*d,const void*s,size_t b){if(emu::capture){emu::capture->push_back([=]{memmove(d,s,b);});return 0;}memmove(d,s,b);return 0;}
extern "C" {
long emu_launches(){return emu::launches;}
const char* my_hip_error_string(int32_t e){return "emu error";}
int32_t my_hip_device_count(int32_t*c){*c=1;return 0;}
int32_t my_hip_set_device(int32_t){return 0;}
int32_t my_hip_mem_free(size_t*b){*b=(size_t)16<<30;return 0;}
int32_t my_hip_wmma_gfx12_supported(){return 1;}
int32_t my_hip_pci_bus_id(int32_t,char*b,int32_t l){snprintf(b,l,"0000:00:00.0");return 0;}
int32_t my_hip_device_info(int32_t,char*n,size_t nl,char*a,size_t al,size_t*m,int32_t*ws){snprintf(n,nl,"emu");snprintf(a,al,"gfx1201");*m=(size_t)16<<30;*ws=32;return 0;}
int32_t my_hip_device_cu_count(int32_t,int32_t*c){*c=64;return 0;}
int32_t my_hip_versions(int32_t*a,int32_t*b){*a=*b=0;return 0;}
int32_t my_hip_event_synchronize(void*){return 0;}
int32_t my_hip_event_query(void*){return 0;}
int32_t my_hip_malloc(void**p,size_t b){*p=aligned_alloc(256,(b+511)&~(size_t)255);memset(*p,0xAB,(b+511)&~(size_t)255);return 0;}
int32_t my_hip_free(void*p){free(p);return 0;}
int32_t my_hip_memcpy_h2d(void*d,const void*s,size_t b,void*){return copy(d,s,b);}
int32_t my_hip_memcpy_d2h(void*d,const void*s,size_t b,void*){return copy(d,s,b);}
int32_t my_hip_memcpy_d2d(void*d,const void*s,size_t b,void*){return copy(d,s,b);}
int32_t my_hip_stream_create(void**s){*s=malloc(8);return 0;}
int32_t my_hip_stream_destroy(void*s){free(s);return 0;}
int32_t my_hip_stream_sync(void*){return 0;}
int32_t my_hip_event_create(void**e){*e=malloc(8);return 0;}
int32_t my_hip_event_destroy(void*e){free(e);return 0;}
int32_t my_hip_event_record(void*,void*){return 0;}
int32_t my_hip_stream_wait_event(void*,void*){return 0;}
int32_t my_hip_event_elapsed_ms(float*m,void*,void*){*m=0;return 0;}
int32_t my_hip_stream_begin_capture(void*){emu::capture=new emu::Graph;return 0;}
int32_t my_hip_stream_end_capture_instantiate(void*,void**g){*g=emu::capture;emu::capture=nullptr;return 0;}
int32_t my_hip_graph_launch(void*g,void*){for(auto&f:*(emu::Graph*)g)f();return 0;}
int32_t my_hip_graph_exec_destroy(void*g){delete (emu::Graph*)g;return 0;}
}
// Plain versions of the matmul.hip functions that Nano calls.
#ifndef EMU_MATMUL
extern "C" int32_t my_hip_matmul_f32(const float*x,const float*w,float*y,int32_t m,int32_t n,int32_t k,void*){
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){float s=0;for(int c=0;c<k;c++)s+=x[(long)i*k+c]*w[(long)j*k+c];y[(long)i*n+j]=s;}return 0;}
extern "C" int32_t my_hip_matmul_wmma(const float*x,const uint16_t*w,float*y,int32_t m,int32_t n,int32_t k,void*){
 const _Float16*f=(const _Float16*)w;for(int i=0;i<m;i++)for(int j=0;j<n;j++){float s=0;for(int c=0;c<k;c++)s+=(float)(_Float16)x[(long)i*k+c]*(float)f[(long)j*k+c];y[(long)i*n+j]=s;}return 0;}
extern "C" int32_t my_hip_f32_to_f16(const float*x,uint16_t*y,int64_t n,void*){for(int64_t i=0;i<n;i++)((_Float16*)y)[i]=(_Float16)x[i];return 0;}
extern "C" int32_t my_hip_matmul_wmma_f16_f32(const uint16_t*x,const uint16_t*w,float*y,int32_t m,int32_t n,int32_t k,void*){
 const _Float16*g=(const _Float16*)x,*f=(const _Float16*)w;for(int i=0;i<m;i++)for(int j=0;j<n;j++){float s=0;for(int c=0;c<k;c++)s+=(float)g[(long)i*k+c]*(float)f[(long)j*k+c];y[(long)i*n+j]=s;}return 0;}
extern "C" int32_t my_hip_matmul_wmma_i8_blk256_f32(const int8_t*x,const float*sx,const int8_t*w,const float*sw,float*y,int32_t m,int32_t n,int32_t k,void*){
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){float s=0;for(int b=0;b<k/256;b++){int a=0;const int8_t*p=x+(long)i*k+b*256,*q=w+(long)j*k+b*256;for(int c=0;c<256;c++)a+=p[c]*q[c];s+=(float)a*(sx[(long)i*(k/256)+b]*sw[(long)j*(k/256)+b]);}y[(long)i*n+j]=s;}return 0;}
#endif
