if __name__ == '__main__':
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__)) 
    import sys
    
    import numpy as np
    import torch
    from torch.distributions import Kumaraswamy
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.optim import optimize_acqf
    from botorch.optim.optimize import optimize_acqf_list
    from botorch.utils.multi_objective.pareto import is_non_dominated
    from botorch.test_functions.multi_objective import DTLZ2, VehicleSafety,ZDT1
    from bope.problem import VLMOP3,NegativeVehicleSafety,KumaraswamyCDFProduct,AdaptedOSY,CarCabDesign
    from bope.problem import LinearUtility,ExponentialUtility,CobbDouglas,QuadraticUtility,LinearExponential
    from bope.utilis import (get_initial_points,pairwise_comparison_GP,generate_all_pairs,
                            get_corresponding_XY_pairs,generate_new_pair,pairwise_comparison_choice_noise,
                            pairwise_comparison_utility_noise,find_all_diff_indices)
    from bope.model import (fit_outcome_model,fit_pref_model_GP,utility_model_training_noiseless,
                            scale_neural_network)
    from bope.acquisition import UtilityEI,UtilityEI_MultiModel,Mean_MultiModel,qEUBO_MultiModel
    from bope.acquisition import qExpectedUtilityOfBestOption  
    import random
    from bope.variables import NUM_RESTARTS,RAW_SAMPLES,OPTIONS   
    import torch.multiprocessing as mp
    from bope.acquisition import DEUBO_NN
    from botorch.acquisition import LearnedObjective
    from bope.variables import NUM_RESTARTS,RAW_SAMPLES,OPTIONS 
    from collections import Counter

    import warnings
    from botorch.exceptions.warnings import BadInitialCandidatesWarning

    import torch.nn as nn

    torch.set_default_dtype(torch.double)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.double
    
    
        

    ########################### define the problem #############################################3
    problem_information = []

    temp={}
    temp['experiment_name'] = 'ZDT1_10d_LinearExponential' 
    temp['input_dim'] = 10
    temp['output_dim'] = 2
    temp['multioutput_fun'] = ZDT1(dim=temp['input_dim'],num_objectives=temp['output_dim'] ,negate=True) 
    temp['UtilityFunction'] = LinearExponential()  
    temp['exp_num'] = 50
    temp['best_U'] = 67.83067983438613
    problem_information.append(temp)

    temp={}
    temp['experiment_name'] = 'DTLZ2_LinearUtilityLowDimension' 
    temp['input_dim'] = 3
    temp['output_dim'] = 2
    temp['multioutput_fun'] = DTLZ2(dim=temp['input_dim'],num_objectives=temp['output_dim'] ,negate=True) 
    temp['UtilityFunction'] = LinearUtility(theta=torch.tensor([3.5,6.5]))  
    temp['exp_num'] = 30
    temp['best_U'] = -3.5
    problem_information.append(temp)
    
    
    temp={}
    temp['experiment_name'] = 'VLMOP3_ExponentialUtility' 
    temp['input_dim'] = 2
    temp['output_dim'] = 3
    temp['multioutput_fun'] = VLMOP3()
    temp['UtilityFunction'] = ExponentialUtility(theta=torch.tensor([0.35]))  
    temp['exp_num'] = 50
    temp['best_U'] = -181.1189064775784
    problem_information.append(temp)
    

    temp={}
    temp['experiment_name'] = 'OSY_Quadratic' 
    temp['input_dim'] = 6
    temp['output_dim'] = 8
    temp['multioutput_fun'] = AdaptedOSY(noise_std=0.) 
    temp['UtilityFunction'] = QuadraticUtility() 
    temp['exp_num'] = 50
    temp['best_U'] = 305.4552
    problem_information.append(temp)
    


    temp={}
    temp['experiment_name'] = 'VehicleSafety_KumaraswamyCDF'   
    temp['input_dim'] = 5
    temp['output_dim'] = 3
    temp['multioutput_fun'] = NegativeVehicleSafety(noise_std=0.)
    concentration1 = torch.tensor([0.5, 1, 1.5])
    concentration2 = torch.tensor([1.0, 2.0, 3.0])
    Y_bounds = torch.tensor(
                                [
                                    [0, 0, 0],
                                    [1, 1, 1],
                                ]
                            )
    temp['UtilityFunction'] = KumaraswamyCDFProduct(
                                concentration1=concentration1, concentration2=concentration2, Y_bounds=Y_bounds)
    temp['exp_num'] = 50
    temp['best_U'] = 0.898360063231304
    problem_information.append(temp)


    temp={}
    temp['experiment_name'] = 'CarCabDesign' 
    temp['input_dim'] = 7
    temp['output_dim'] = 9
    temp['multioutput_fun'] = CarCabDesign(noise_std=0.)
    temp['UtilityFunction'] = CobbDouglas(theta=torch.tensor([0.75,0.5,0.5,0.3,0.7,0.5,0.65,0.8,0.55])) 
    temp['exp_num'] = 50
    temp['best_U'] =  40.436247758433794
    problem_information.append(temp)

    #########################################################################################

    sample_num = 256
    sampling_policy_name = 'ftrue'
    noise_type = 'no_noise'
          
    for information in problem_information:
        
        # read the information
        experiment_name = information['experiment_name'] 
        input_dim = information['input_dim'] 
        output_dim = information['output_dim'] 
        multioutput_fun = information['multioutput_fun']
        UtilityFunction = information['UtilityFunction'] 
        exp_num = information['exp_num'] 
        best_U = information['best_U'] 
        
        
        if input_dim<=5:
            NUM_Y_INITIAL = 16
            NUM_PAIRS = 10
        else:
            NUM_Y_INITIAL = 32
            NUM_PAIRS = 20
            
            
        q_preference = 1
        q_design = 1
                       
        print('initial sample num: ',NUM_Y_INITIAL)
        print('initial pairwise num: ',NUM_PAIRS)
        
        
        if len(sys.argv) > 1:
            
            experiment_number = int(sys.argv[1])
            print('experiment id: ',experiment_number)
            filename = [experiment_name, sampling_policy_name, str(experiment_number)]
            
            print(filename)
            results_filename = '_'.join(filename)

            random.seed(1234+experiment_number)
            torch.manual_seed(1234+experiment_number)
            
            init_Y_BO_num = NUM_Y_INITIAL
            X_bounds = multioutput_fun.bounds
            X_BO = get_initial_points(X_bounds,init_Y_BO_num,device,dtype,seed=experiment_number)
            Y_BO = multioutput_fun(X_BO)
            

            utility_record = UtilityFunction(Y_BO)
            print('the best utility is: ',utility_record.max()) 


            # experiment run
            train = True
            
            best_record = []
            
            for iter in range(exp_num):
                
                if train:

                    print('run index: ',iter)

                    random.seed(iter)
                    torch.manual_seed(iter)

                    # Build the output surrogate model
                    output_model = fit_outcome_model(X=X_BO, Y=Y_BO, X_bounds=X_bounds)
                    
                    
                    
                    if experiment_name=='DTLZ2_LinearUtilityLowDimension':
                        class LinearUtility(torch.nn.Module):

                            def __init__(self, theta):
                                super().__init__()
                                self.register_buffer("theta", theta)

                            def calc_raw_util_per_dim(self, Y):
                                # Element-wise multiplication should work with broadcasting
                                return Y * self.theta.to(Y)

                            def forward(self, Y, X=None):
                              
                                return torch.matmul(Y, self.theta.to(Y).view(-1, 1)) 
                            
                        def ftrue(y1,y2):
                            fun = LinearUtility(theta=torch.tensor([0.35*10,0.65*10]))
                            
                            return fun(y1),fun(y2)
                      
                      
                    elif experiment_name=='VLMOP3_ExponentialUtility':
                        class ExponentialUtility(torch.nn.Module):
                            def __init__(self, theta, m=3):
                                super().__init__()
                                self.register_buffer("theta", theta)  # theta is a constant buffer
                                self.m = m

                            def forward(self, Y):
                                """
                                Y: Tensor of shape (num, num, 1, dimension)
                                """
                                # Ensure theta is squeezed to shape (1,) if necessary
                                theta_aux = self.theta.squeeze()

                                # Directly apply the utility function on the last dimension (dimension) without reshaping
                                # We apply element-wise operations: (1 - exp(-theta * Y)) for each element in Y
                                exp_val = 1. - torch.exp(-theta_aux * Y)  # Apply the exponential utility function element-wise
                                
                                # Sum over the last dimension (dimension) and normalize by m
                                utility_val = torch.sum(exp_val, dim=-1, keepdim=True) / theta_aux  # Sum over the dimension
                                utility_val /= self.m  # Normalize by m (average over the groups)

                                return utility_val

                                                
                        def ftrue(y1,y2):
                                fun = ExponentialUtility(theta=torch.tensor([0.35]))
                                
                                return fun(y1),fun(y2)  
                            
                            
                    elif experiment_name=='OSY_Quadratic':
                        
                        class QuadraticUtility(torch.nn.Module):
                            def __init__(self):
                                super().__init__()

                            def forward(self, Y, X=None):
                                # Calculate the quadratic utility naturally without reshaping or removing dimensions
                                return torch.sum(Y ** 2, dim=-1, keepdim=True) 

                            
                        def ftrue(y1,y2):
                            fun = QuadraticUtility()
                            
                            return fun(y1),fun(y2)
                        
                    elif experiment_name=='VehicleSafety_KumaraswamyCDF' :
                        
                        
                        class temp_KumaraswamyCDF(torch.nn.Module):
                            def __init__(self, concentration1, concentration2, Y_bounds):
                                super().__init__()
                                self.register_buffer("concentration1", concentration1)
                                self.register_buffer("concentration2", concentration2)
                                self.register_buffer("Y_bounds", Y_bounds)
                                self.kdist = Kumaraswamy(concentration1, concentration2)

                            def calc_raw_util_per_dim(self, Y):
                                Y_bounds = self.Y_bounds

                                Y = (Y - Y_bounds[0, :]) / (Y_bounds[1, :] - Y_bounds[0, :])
                                eps = 1e-6
                                Y = torch.clamp(Y, min=eps, max=1 - eps)

                                util_val = self.kdist.cdf(Y)

                                return util_val

                            def forward(self, Y, X=None):
                                util_val = self.calc_raw_util_per_dim(Y)
                                util_val = util_val[..., ::2] * util_val[..., 1::2]
                                util_val = util_val.sum(dim=-1, keepdim=True)

                                return util_val
                
    
                        def ftrue(y1,y2):
                            
                            concentration1 = torch.tensor([0.5, 1, 1.5])
                            concentration2 = torch.tensor([1.0, 2.0, 3.0])
                            Y_bounds = torch.tensor(
                                                        [
                                                            [0, 0, 0],
                                                            [1, 1, 1],
                                                        ])


                            fun =  temp_KumaraswamyCDF(
                                concentration1=concentration1, concentration2=concentration2, Y_bounds=Y_bounds)
                            
                            return fun(y1),fun(y2)
                        
                    elif experiment_name=='CarCabDesign' :
                        class CobbDouglas(torch.nn.Module):
                            def __init__(self, theta, m=9):
                                super().__init__()
                                self.register_buffer("theta", theta)
                                self.m = m

                            def forward(self, Y, X=None):
                                # Ensure Y is already in the correct shape [batch_size, m]
                                result = 50 * torch.prod((Y + 0.5) ** self.theta, dim=-1,keepdim=True)
                                return result
                            
                        def ftrue(y1,y2):
                            fun = CobbDouglas(theta=torch.tensor([0.75,0.5,0.5,0.3,0.7,0.5,0.65,0.8,0.55]))
                            
                            return fun(y1),fun(y2)
                        

                    scale_utility_models_list = []
                    best_f_list = [] 
                    scale_model_temp = ftrue
                    scale_utility_models_list.append(scale_model_temp)

                    estimated_utility_max =  scale_model_temp(Y_BO,Y_BO)[0].max().item()
                    best_f_list.append(estimated_utility_max)
                    
                    print('again max U: ',best_f_list)
                    
                    acqf = UtilityEI_MultiModel(model=output_model,
                        utility_model_list= scale_utility_models_list,
                        best_f_list = best_f_list)
                    

                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always", BadInitialCandidatesWarning)  # Only catch this specific warning

                        torch.manual_seed(1234+iter)
                        X_next, val = optimize_acqf(
                                acq_function=acqf,
                                bounds=X_bounds,
                                q=q_design,
                                num_restarts=NUM_RESTARTS,
                                raw_samples=RAW_SAMPLES,
                                options=OPTIONS)
                        
                        no_progress = False 
                        if iter>=8: 
                            if all(best_record[-1] == elem for elem in best_record[-10:]):
                                no_progress = True
                                best_record.append([10000])
                            else:
                                no_progress = False
                                            
                    
                        if any(issubclass(warning.category, BadInitialCandidatesWarning) for warning in w) or no_progress:
                            
                            print("Caught a BadInitialCandidatesWarning!")
                            
                            acqf = Mean_MultiModel(model=output_model,
                                        utility_model_list=scale_utility_models_list)
                            
                            torch.manual_seed(1234+iter)
                            X_next, val = optimize_acqf(
                                    acq_function=acqf,
                                    bounds=X_bounds,
                                    q=q_design,
                                    num_restarts=NUM_RESTARTS,
                                    raw_samples=RAW_SAMPLES,
                                    options=OPTIONS)
                                 
                      
                        else:
                            print("No BadInitialCandidatesWarning was caught.")
                            
                    
                    # if we pick the next solution repeatedly, we randomly choose one
                    matches = torch.all(torch.eq(X_BO, X_next), dim=1)
                    is_equal = torch.any(matches)
                    if is_equal:
                        X_next = get_initial_points(X_bounds,1,device,dtype,seed=experiment_number+iter)
                        

                    Y_next = multioutput_fun(X_next)

                    # update the observation
                    X_BO = torch.cat((X_BO, X_next))
                    Y_BO = torch.cat((Y_BO, Y_next))


                    utility_record = UtilityFunction(Y_BO)
                    print(utility_record[-1])
                    print('the best utility is: ',utility_record.max())
                    best_record.append(utility_record.max().item())
                    
                    if best_U - utility_record.max()<10**(-5.):
                        train= False
                        
                    # record the utility
                    try:
                        np.savetxt(noise_type+'/ftrue/'+results_filename, utility_record.numpy())
                    except:
                        os.makedirs(noise_type+'/ftrue/', exist_ok=True)
                    


                    
                else:
                    print('very good performance, so we stop early!')
                    break
                               
        else:
            print('please give an index when running .py file!')
