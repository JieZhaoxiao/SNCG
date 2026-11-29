"""Integer API compatibility for pinned L2T, LOGIT and Logit-Margin.

Convert only interpolation/padding dimensions. Preserve sampled values,
random draws, transform chains, loss functions and gradient update rules.
"""
import ast
from pathlib import Path


def repair_parent(parent,path,method):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'))
    class_name='dim' if method=='l2t' else parent.__name__
    name='__call__' if method=='l2t' else 'transform'
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name]
    if len(classes)!=1:raise RuntimeError('Expected native resize class '+class_name)
    methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name==name]
    if len(methods)!=1:raise RuntimeError('Expected native resize method '+name)
    class Sizes(ast.NodeTransformer):
        count=0
        def sequence(self,node):
            if not isinstance(node,(ast.List,ast.Tuple)):raise RuntimeError('Unexpected resize argument syntax')
            node.elts=[ast.Call(func=ast.Name(id='int',ctx=ast.Load()),args=[v],keywords=[]) for v in node.elts]
            self.count+=1;return node
        def visit_Call(self,node):
            node=self.generic_visit(node);fn=ast.unparse(node.func)
            if fn=='F.interpolate':
                for kw in node.keywords:
                    if kw.arg=='size':kw.value=self.sequence(kw.value)
            elif fn=='F.pad':node.args[1]=self.sequence(node.args[1])
            return node
    convert=Sizes();node=convert.visit(methods[0])
    if convert.count!=3:raise RuntimeError('Expected two resizes and one padding call')
    code=ast.Module(body=[node],type_ignores=[]);ast.fix_missing_locations(code)
    module=sys.modules[parent.__module__];namespace={}
    exec(compile(code,str(path),'exec'),module.__dict__,namespace)
    target=module.dim if method=='l2t' else parent
    setattr(target,name,namespace[name])
