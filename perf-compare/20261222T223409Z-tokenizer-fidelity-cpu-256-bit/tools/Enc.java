package cab.ml.juno.kit;
import java.nio.file.Path; import java.util.*;
import cab.ml.juno.node.GgufReader; import cab.ml.juno.tokenizer.GgufTokenizer;
public class Enc { public static void main(String[] a) throws Exception {
 int size=Integer.parseInt(a[0]), warm=Integer.parseInt(a[1]);
 for(int m=2;m<a.length;m++){ GgufTokenizer t; try(GgufReader r=GgufReader.open(Path.of(a[m]))){t=GgufTokenizer.load(r);}
  String s=EncodeTimeProbe.words(QualityProbe.text(),size); for(int i=0;i<warm;i++)t.encode(s);
  double[] ms=new double[5]; int n=0; for(int i=0;i<5;i++){long b=System.nanoTime(); n=t.encode(s).length; ms[i]=(System.nanoTime()-b)/1e6;} Arrays.sort(ms);
  System.out.printf(Locale.ROOT,"%s words=%d tokens=%d median=%.1f min=%.1f max=%.1f ms%n",Path.of(a[m]).getFileName(),size,n,ms[2],ms[0],ms[4]); } System.exit(0);} }
