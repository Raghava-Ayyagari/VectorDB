#include <iostream>
#include "HNSW.h"
#include <eigen3/Eigen/Dense>
#include <cmath>
int main(){
    HNSW::HNSW *Structure=new HNSW::HNSW();
    int dim=128;
    Eigen::MatrixXf Vectors(dim,1);
    Vectors.col(static_cast<Eigen::Index>(0))=Eigen::VectorXf::Zero(dim);
    Structure->vectors=Vectors;
    Structure->Mmax=20;
    Structure->Entry=nullptr;
    std::vector<struct HNSW::Node *>Nodes;
    Structure->Nodes=Nodes;
    Structure->MaxLayer=-1;
    int N=100000;
    float normalisation=((float)(1.0))/((float)std::log((double)Structure->Mmax));
    for(int i=0;i<N;i+=1){
        Eigen::VectorXf V=Eigen::VectorXf::Random(dim);
        HNSW::insert(Structure,V,40,normalisation);
    }
    Eigen::VectorXf V=Eigen::VectorXf::Random(dim);
    int K=5;
    std::set<std::pair<float,struct HNSW::Node *>> kNearestNeigbours=HNSW::KNN(Structure,V,K);
    std::cout<<K<<" nearest neighbours with distances\n";
    int index=0;
    for(auto it=kNearestNeigbours.begin();it!=kNearestNeigbours.end();it++){
        std::cout<<index<<" "<<(*it).second->index<<"at distance of "<<std::fixed<<std::setprecision(7)<<(*it).first<<" from query vector\n";
        index+=1;
    }
}