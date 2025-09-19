if __name__ == '__main__':
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__)) 
    import sys
    
    import numpy as np
    import torch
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
    from bope.model import (fit_outcome_model,LinearModel,LaplaceShiftLogNormalBayesianPairwiseComparison,
                            scale_neural_network,LaplaceBayesianPairwiseComparison)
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



    torch.set_default_dtype(torch.double)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.double
    
    
    noise_type = 'utility_noise' 
    preference_noise = 0.1
     

    if preference_noise == 0.0:
        
        print('we have no noise')
        noise_type = 'no_noise'
        pairwise_comparison_function = pairwise_comparison_choice_noise 

    else:
        
        print('we have noise in pairwise comparison')
        if noise_type == 'choice_noise':
            
            pairwise_comparison_function = pairwise_comparison_choice_noise
        
        elif noise_type == 'utility_noise':

            pairwise_comparison_function = pairwise_comparison_utility_noise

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
    sample_num = 32
    sampling_policy_name = 'Linear_Normal' 
          
        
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
            print('the best utility is: ',utility_record.max()) #print the initial best utility

            # Find the initial pairwise comparison in the Pareto Front
            X_pareto, Y_pareto = X_BO[is_non_dominated(Y_BO)],Y_BO[is_non_dominated(Y_BO)]

            pairwise_information = {'X':[],'Y':[],'prefer':[]}
            num_pairs = NUM_PAIRS  # Specify the number of initial pairs you want
            results = get_corresponding_XY_pairs(X_pareto, Y_pareto, num_pairs)
            for element in results:
                pairwise_information['Y'].append(element[2:])
                prefer_res = pairwise_comparison_function(UtilityFunction,element[2:],noise=preference_noise)
                
                pairwise_information['prefer'].append(prefer_res)

            # experiment run
            train = True
            
            best_record= []
            best_record.append(utility_record.max().item())

            for iter in range(exp_num):
                
                
                if train:

                    print('run index: ',iter)

                    random.seed(iter)
                    torch.manual_seed(iter)

                    # Build the output surrogate model
                    output_model = fit_outcome_model(X=X_BO, Y=Y_BO, X_bounds=X_bounds)
                    
                    # Build the utility surrogate model 
                    Y1 = torch.stack([pair[0] for pair in pairwise_information['Y']])
                    Y2 = torch.stack([pair[1] for pair in pairwise_information['Y']])
                    pre_res = torch.tensor(pairwise_information['prefer'])
                    
                    if sampling_policy_name == 'Linear_Normal':
                        try:
                            model = LaplaceBayesianPairwiseComparison(prior_var=1.)
                            model.fit(Y1, Y2, pre_res)

                            #sample parameters:
                            mean = model.weights_map
                            covariance_matrix = model.hessian_inv 

                            print('weight mean: ',mean)
                            print('covariance_matrix: ',covariance_matrix)

                            if covariance_matrix[0][1]<-1:
                                covariance_matrix[torch.arange(covariance_matrix.size(0)), torch.flip(torch.arange(covariance_matrix.size(1)), [0])] = 0

                            if covariance_matrix[0][0] is torch.nan:
                                covariance_matrix.fill_diagonal_(1)
                        except:
                            print('issues in Laplace, we do random positive weights')
                            mean = random_tensor_1d = torch.rand(output_dim)
                            covariance_matrix = torch.full((output_dim, output_dim), 0.5) + 0.5 * torch.eye(output_dim)

                        mvn = torch.distributions.MultivariateNormal(mean, covariance_matrix)
                        para_samples = mvn.sample((sample_num,))
                        
                    elif sampling_policy_name == 'Linear_ShiftLogNormal':
                        model = LaplaceBayesianPairwiseComparison(prior_var=1.)
                        model.fit(Y1, Y2, pre_res)

                        #sample parameters:
                        mean = model.phi_weights_map
                        covariance_matrix = model.hessian_inv 

                        if covariance_matrix[0][1]<-1:
                            covariance_matrix[torch.arange(covariance_matrix.size(0)), torch.flip(torch.arange(covariance_matrix.size(1)), [0])] = 0

                        if covariance_matrix[0][0] is torch.nan:
                            covariance_matrix.fill_diagonal_(1)

                        mvn = torch.distributions.MultivariateNormal(mean, covariance_matrix)
                        para_samples = mvn.sample((sample_num,))
                        para_samples = torch.exp(para_samples)+ torch.clamp(model.delta_map, min=0.0)
                        
                    
                    scale_utility_models_list = []
                    best_f_list = []
                    
                    for ii in range(sample_num):
                    
                        lm_temp = LinearModel(para_samples[ii],output_size=output_dim)
                        estimated_utility_max =  lm_temp(Y_BO,Y_BO)[0].max().item()
                        
                        best_f_list.append(estimated_utility_max)
                        scale_utility_models_list.append(lm_temp)
                                    

                    acqf = UtilityEI_MultiModel(model=output_model,
                        utility_model_list=scale_utility_models_list,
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

                        no_progress = all(x == best_record[-1] for x in best_record[-5:]) if len(best_record) >= 5 else False

                        if no_progress or any(issubclass(warning.category, BadInitialCandidatesWarning) for warning in w):
                            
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
                        print('oh we have repeated solution')
                        X_next = get_initial_points(X_bounds,1,device,dtype,seed=experiment_number+iter)
                        
                    print('my next evaluation',X_next)

                    Y_next = multioutput_fun(X_next)
                    #print('my chosen output: ',Y_next)

                    # update the observation
                    X_BO = torch.cat((X_BO, X_next))
                    Y_BO = torch.cat((Y_BO, Y_next))

                    utility_record = UtilityFunction(Y_BO)
                    print('the best utility is: ',utility_record.max())
                    
                    if best_U - utility_record.max()<10**(-5.):
                        train= False
                        
                    ############## preference choice (EUBO) ##########################################
                    X_pareto, Y_pareto = X_BO[is_non_dominated(Y_BO)],Y_BO[is_non_dominated(Y_BO)]

                    if iter<exp_num-1: 
                        
                        # If we only compare what is observed  
                        all_candidates = generate_all_pairs(Y_BO,pairwise_information['Y'])
                        indices = torch.randperm(Y_BO.shape[0])[:2] 
                        Y_new_pair_list = [Y_BO[indices]]
                        
                        # we ask the DM about his preference
                        random.seed(1234+experiment_number+iter)
                        torch.manual_seed(1234+experiment_number+iter)
            
                        for ii in range(q_preference):
                            
                            pair_temp = Y_new_pair_list[ii]
                            print('pair: ',pair_temp)
                            pairwise_information['Y'].append(pair_temp) 
                            prefer_res = pairwise_comparison_function(UtilityFunction,pair_temp,noise=preference_noise)
                            pairwise_information['prefer'].append(prefer_res)
                                                      

                    # record the utility
                    utility_record = UtilityFunction(Y_BO)

                    best_record.append(utility_record.max().item())

                    try:
                        np.savetxt(noise_type+'/Linear/'+results_filename, utility_record.numpy())
                    except:
                        os.makedirs(noise_type+'/Linear/', exist_ok=True)
       
                    
                else:
                    print('very good performance, so we stop early!')
                    break
                               
        else:
            print('please give an index when running .py file!')
