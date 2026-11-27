"""Restore AITL's native free helper; do not edit the frozen attack sources.

The original integration routes torch.autograd.grad to self._autograd_grad
even inside module-level functions. That fails before producing any AITL
image. Restore only get_transform_list from the pinned original AST. Source
attack methods, samplers, auxiliary loss and all numeric settings stay intact.
"""
import ast
from pathlib import Path


def restore_helper(module,path):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_transform_list']
    if len(nodes)!=1:raise RuntimeError('Expected exactly one native AITL get_transform_list')
    node=nodes[0]
    if any(isinstance(n,ast.Name) and n.id=='self' for n in ast.walk(node)):raise RuntimeError('Native AITL helper unexpectedly requires self')
    code=ast.Module(body=[node],type_ignores=[]);ast.fix_missing_locations(code)
    exec(compile(code,str(path),'exec'),module.__dict__)
    # Modern interpolation requires Python integer dimensions. Preserve every
    # sampled value and RNG call; coerce only the arguments at the API boundary.
    class IntegerSizes(ast.NodeTransformer):
        def __init__(self):self.count=0
        def sizes(self,node):
            if not isinstance(node,(ast.List,ast.Tuple)):raise RuntimeError('Unexpected AITL size syntax')
            node.elts=[ast.Call(func=ast.Name(id='int',ctx=ast.Load()),args=[v],keywords=[]) for v in node.elts]
            self.count+=1;return node
        def visit_Call(self,node):
            node=self.generic_visit(node);name=ast.unparse(node.func)
            if name=='F.interpolate':
                for kw in node.keywords:
                    if kw.arg=='size':kw.value=self.sizes(kw.value)
            elif name=='F.pad':node.args[1]=self.sizes(node.args[1])
            return node
    transformer=IntegerSizes()
    functions=[transformer.visit(n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('input_resize','input_crop')]
    if len(functions)!=2 or transformer.count!=5:raise RuntimeError('Unexpected native AITL resize/padding implementation')
    code=ast.Module(body=functions,type_ignores=[]);ast.fix_missing_locations(code)
    exec(compile(code,str(path),'exec'),module.__dict__)
