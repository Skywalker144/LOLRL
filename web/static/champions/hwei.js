import {placeholder} from "./placeholder.js";
import {column,gem} from "./rig.js";

export const hwei = placeholder("hwei","异画师","Hwei",
  ["落款","主题：灾","主题：靖","主题：悚","焚心绚华绘"],["#392744","#5b5678","#e6a2ef"],
  {range:550,height:160,width:20,details({arms,skin}) {
    column(arms[1],skin.dark,4,-22,16,3,4,76);
    gem(arms[1],skin.light,4,18,16,8);
  }});

export const subjectNames = [null,"主题：灾","主题：靖","主题：悚"];
const spellNames = [["没骨火","攒聚雷","连皴山"],["飞染","渲浓","宿墨"],["阴沉变意","滞涩幽瞳","双钩血喉"]];
export const subjects = [hwei.abilities,...spellNames.map(([Q,W,E])=>({
  ...hwei.abilities,
  Q:{...hwei.abilities.Q,label:Q}, W:{...hwei.abilities.W,label:W}, E:{...hwei.abilities.E,label:E},
  R:{...hwei.abilities.R,label:"笔洗"},
}))];
